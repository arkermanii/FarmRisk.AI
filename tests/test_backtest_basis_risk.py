"""
Validation tests for the FarmRisk.AI schema migration, digital-twin wrapper and
basis-risk back-test. These are the scenario stress-tests the engine spec calls
for: they exercise the geometry math, the epsilon = |Y_actual - Y_index| metric,
the R^2 machinery and the GPD tail fit on a freshly built + migrated database.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.ingestion.database_initializer import build_database
from src.ingestion.schema_migration import (
    apply_migration,
    polygon_metrics,
    register_asset,
    haversine_km,
)
from src.engine.crop_model import get_crop_model, WeatherInput, TrendVector
from src.pricing.backtest import (
    r_squared,
    detrend,
    ols_trend,
    fit_gpd,
    run_backtest,
    R2_TARGET,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def migrated_db() -> Path:
    """Build a fresh farmrisk.db and apply migration 002 into a temp dir."""
    tmp = Path(tempfile.mkdtemp(prefix="farmrisk_test_"))
    db = tmp / "farmrisk.db"
    build_database(db_path=db, overwrite=True)
    apply_migration(db_path=db, seed=True)
    return db


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def test_polygon_metrics_area_and_centroid():
    # ~0.02 x 0.02 degree box near 43.69N -> ~330-360 ha.
    poly = {
        "type": "Polygon",
        "coordinates": [[
            [-81.60, 43.68], [-81.58, 43.68],
            [-81.58, 43.70], [-81.60, 43.70], [-81.60, 43.68],
        ]],
    }
    lon, lat, area = polygon_metrics(poly)
    assert -81.60 < lon < -81.58
    assert 43.68 < lat < 43.70
    assert 300.0 < area < 400.0            # sanity band for the box


def test_polygon_winding_invariance():
    ccw = {"type": "Polygon", "coordinates": [[
        [0, 0], [0.01, 0], [0.01, 0.01], [0, 0.01], [0, 0]]]}
    cw = {"type": "Polygon", "coordinates": [[
        [0, 0], [0, 0.01], [0.01, 0.01], [0.01, 0], [0, 0]]]}
    _, _, area_ccw = polygon_metrics(ccw)
    _, _, area_cw = polygon_metrics(cw)
    assert area_ccw == pytest.approx(area_cw, rel=1e-6)   # winding-independent


def test_haversine_symmetric_and_zero():
    assert haversine_km(43.7, -81.5, 43.7, -81.5) == pytest.approx(0.0, abs=1e-9)
    d1 = haversine_km(43.7, -81.5, 42.4, -82.2)
    d2 = haversine_km(42.4, -82.2, 43.7, -81.5)
    assert d1 == pytest.approx(d2, rel=1e-9)
    assert d1 > 100.0                       # ~150 km between the two counties


# --------------------------------------------------------------------------- #
# Migration + asset registration
# --------------------------------------------------------------------------- #

def test_migration_is_idempotent(migrated_db):
    c1 = apply_migration(db_path=migrated_db, seed=True)
    c2 = apply_migration(db_path=migrated_db, seed=True)
    assert c1 == c2                          # re-running changes nothing
    assert c1["crop_phenology_stages"] == 11


def test_register_asset_persists_geometry(migrated_db):
    poly = {"type": "Polygon", "coordinates": [[
        [-81.60, 43.68], [-81.58, 43.68],
        [-81.58, 43.70], [-81.60, 43.70], [-81.60, 43.68]]]}
    metrics = register_asset(
        migrated_db, "ON-HUR-FARM-TEST", 1, "winter_wheat", poly, "2025-10-05"
    )
    assert metrics["area_ha"] > 0
    conn = sqlite3.connect(str(migrated_db))
    try:
        row = conn.execute(
            "SELECT crop_id, area_ha, grid_offset_km FROM asset_geometries "
            "WHERE asset_code = ?", ("ON-HUR-FARM-TEST",)
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row[0] == "winter_wheat"
    assert row[1] == pytest.approx(metrics["area_ha"], rel=1e-6)


# --------------------------------------------------------------------------- #
# Core statistics
# --------------------------------------------------------------------------- #

def test_r_squared_perfect_and_mean():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r_squared(y, y) == pytest.approx(1.0)
    # Predicting the mean everywhere -> R^2 = 0.
    assert r_squared(y, np.full_like(y, y.mean())) == pytest.approx(0.0)


def test_r_squared_penalises_bias():
    # A constant +1 bias must lower predictive R^2 below the correlation's 1.0.
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r_squared(y, y + 1.0) < 1.0


def test_detrend_removes_linear_trend():
    years = np.arange(2000, 2010)
    values = 2.0 + 0.5 * (years - 2000)     # pure linear trend
    resid, slope = detrend(years, values)
    assert slope == pytest.approx(0.5, rel=1e-6)
    assert np.allclose(resid, 0.0, atol=1e-9)


def test_ols_trend_recovers_slope():
    x = np.arange(10)
    slope, intercept = ols_trend(x, 3.0 * x + 7.0)
    assert slope == pytest.approx(3.0, rel=1e-9)
    assert intercept == pytest.approx(7.0, rel=1e-6)


# --------------------------------------------------------------------------- #
# EVT / GPD
# --------------------------------------------------------------------------- #

def test_gpd_fit_and_monotone_return_levels():
    rng = np.random.default_rng(7)
    # Exponential exceedances -> GPD with xi ~ 0.
    data = rng.exponential(0.3, size=500)
    fit = fit_gpd(data, threshold=float(np.percentile(data, 90)))
    assert fit is not None
    assert fit.scale_beta > 0
    rate = float(np.mean(data > fit.threshold))
    levels = [fit.return_level(rate, rp) for rp in (5, 10, 25, 50)]
    # Return levels must increase with return period.
    assert all(b >= a for a, b in zip(levels, levels[1:]))


def test_gpd_returns_none_when_too_few_exceedances():
    assert fit_gpd(np.array([0.1, 0.2, 0.3]), threshold=0.25) is None


# --------------------------------------------------------------------------- #
# Digital twin
# --------------------------------------------------------------------------- #

def test_crop_model_apsim_falls_back_to_biological():
    times = [f"2020-{m:02d}-15" for m in range(1, 13)] * 2
    times = [f"2020-{((i % 12) + 1):02d}-{((i % 27) + 1):02d}" for i in range(120)]
    w = WeatherInput(
        asset_id="unit_test",
        crop_id="winter_wheat",
        time=times,
        temperature=list(15.0 + 10.0 * np.sin(np.linspace(0, 6.28, 120))),
        soil_moisture=list(0.28 + 0.02 * np.cos(np.linspace(0, 6.28, 120))),
        base_temp_c=0.0,
        flowering_start_gdd=1350.0,
        flowering_end_gdd=1500.0,
        reference_yield_t_ha=5.8,
        trend=TrendVector(0.03, -0.0008, 2020, "SSP2-4.5"),
    )
    sim = get_crop_model("apsim").simulate(w)
    # APSIM binary absent in CI -> transparent fallback, recorded in provenance.
    assert sim.backend == "biological"
    assert sim.provenance.get("fallback_reason") == "apsim_binary_not_found"
    assert 0.0 <= sim.biological_damage_fraction <= 1.0
    assert 0.0 <= sim.yield_index_t_ha <= 5.8


# --------------------------------------------------------------------------- #
# End-to-end back-test
# --------------------------------------------------------------------------- #

def test_backtest_runs_and_reports_epsilon(migrated_db):
    report = run_backtest(db_path=migrated_db, crop_id="winter_wheat", data_source="MOCK")
    assert report.n_records == 63            # 3 counties x 21 years
    assert report.portfolio_mean_abs_basis_error >= 0.0
    assert report.r2_target == R2_TARGET
    assert len(report.per_unit) == 3
    # epsilon is a non-negative absolute error by construction.
    for u in report.per_unit:
        assert u.mean_abs_basis_error >= 0.0
        assert u.worst_epsilon >= 0.0
    assert isinstance(report.meets_r2_target, bool)
    assert report.recommendations                # always emits guidance


def test_backtest_index_provider_perfect_index(migrated_db):
    """A perfect index (== actual yield) must yield epsilon ~ 0 and R^2 == 1."""
    conn = sqlite3.connect(str(migrated_db))
    try:
        truth = {
            (int(u), int(y)): float(v)
            for u, y, v in conn.execute(
                "SELECT unit_id, crop_year, yield_t_ha FROM historical_yields "
                "WHERE crop_type='winter_wheat' AND data_source='MOCK'"
            )
        }
    finally:
        conn.close()

    report = run_backtest(
        db_path=migrated_db,
        crop_id="winter_wheat",
        index_provider=lambda unit_id, year: truth[(unit_id, year)],
    )
    assert report.portfolio_mean_abs_basis_error == pytest.approx(0.0, abs=1e-9)
    assert report.portfolio_r2_raw == pytest.approx(1.0, abs=1e-9)
    assert report.meets_r2_target is True
