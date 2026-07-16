"""
Tests for the two engine wirings:
  1. Satellite NDVI as a calibration predictor — on a panel whose yield is driven
     by crop-health shortfall, ``include_ndvi=True`` lifts the detrended R^2 that
     climate predictors alone cannot reach; and it is graceful (no crash, no
     spurious signal) when no satellite data is present.
  2. The loss model resolves the real farmgate price from ``commodity_prices``
     when present, and falls back to its constant otherwise.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.database_initializer import build_database
from src.ingestion.connectors.satellite_sentinel import ensure_table as ensure_ndvi_table
from src.ingestion.connectors.prices_statcan import write_prices
from src.pricing.calibration import fit_index
from src.pricing.loss_model import (
    ProbabilisticLossModel, LossModelParameters, AssetExposure,
)


# --------------------------------------------------------------------------- #
# Build a synthetic NDVI-driven panel
# --------------------------------------------------------------------------- #

def _build_ndvi_panel(db_path: Path, seed=11, ndvi_strength=3.0, noise=0.08):
    """SYNTH climate + NDVI + yields where yield is driven by NDVI shortfall."""
    build_database(db_path=db_path, overwrite=True)
    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    ensure_ndvi_table(conn)
    units = [r[0] for r in conn.execute("SELECT unit_id FROM spatial_units").fetchall()]
    years = list(range(2018, 2024))

    clim_rows, ndvi_rows, yield_rows = [], [], []
    for u in units:
        base = 5.6 + 0.1 * u
        for k, yr in enumerate(years):
            sev = float(rng.beta(1.6, 2.2))                 # crop-health severity
            ndvi_anom = round(-0.18 * sev + rng.normal(0, 0.01), 4)  # below-normal greenness
            shortfall = max(0.0, -ndvi_anom)
            # Climate predictors are deliberately INDEPENDENT of severity here, so
            # only the NDVI signal carries the yield truth -- this isolates the
            # incremental value of the satellite predictor.
            clim_rows.append((u, yr, 1450.0 + rng.normal(0, 20), 320.0, 430.0, 0.0,
                              int(3 + 6 * rng.random()), 6, int(2 + 6 * rng.random()),
                              round(0.24 + rng.normal(0, 0.01), 4), round(0.19 + rng.normal(0, 0.01), 4),
                              round(rng.normal(0, 0.4), 3),
                              round(-18 + rng.normal(0, 1), 2), 55, "SYNTH"))
            ndvi_rows.append((u, yr, "winter_wheat", round(0.6 + ndvi_anom, 4),
                              round(0.75 + ndvi_anom, 4), round(0.4 + ndvi_anom, 4),
                              5.0, round(0.65 + ndvi_anom, 4),
                              float(50 + 40 * (0.5 - sev)), ndvi_anom, 6, "SYNTH"))
            y = base + 0.03 * k - ndvi_strength * shortfall + rng.normal(0, noise)
            yield_rows.append((u, yr, "winter_wheat", 1000.0, 980.0, round(y, 3),
                               round(y * 980, 1), round(y - 0.03 * k, 3), 0.0, "SYNTH"))

    conn.executemany(
        "INSERT INTO climate_indices_historical (unit_id, crop_year, gdd_base0_c, "
        "gdd_flowering_c, total_precip_mm, precip_anomaly_mm, max_consecutive_dry_days, "
        "frost_days, heat_stress_days_gt30, mean_soil_moisture_vol, min_soil_moisture_vol, "
        "spei_3month, overwinter_min_temp_c, snow_cover_days, data_source) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", clim_rows)
    conn.executemany(
        "INSERT INTO remote_sensing_features (unit_id, crop_year, crop_id, "
        "mean_growing_ndvi, peak_ndvi, min_ndvi, integrated_ndvi, flowering_ndvi, "
        "vci, ndvi_anomaly, n_valid_scenes, data_source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ndvi_rows)
    conn.executemany(
        "INSERT INTO historical_yields (unit_id, crop_year, crop_type, planted_area_ha, "
        "harvested_area_ha, yield_t_ha, production_t, detrended_yield_t_ha, "
        "yield_anomaly_pct, data_source) VALUES (?,?,?,?,?,?,?,?,?,?)", yield_rows)
    conn.commit()
    conn.close()


def test_ndvi_predictor_lifts_r2():
    db = Path(tempfile.mkdtemp(prefix="ndvi_")) / "farmrisk.db"
    _build_ndvi_panel(db, ndvi_strength=3.0, noise=0.06)
    base, _ = fit_index(db_path=db, yield_source="SYNTH", climate_source="SYNTH",
                        include_ndvi=False)
    withn, _ = fit_index(db_path=db, yield_source="SYNTH", climate_source="SYNTH",
                         include_ndvi=True)
    assert withn.r2_detrended > base.r2_detrended + 0.10   # material uplift
    assert withn.coefficients["ndvi_shortfall"] > 0.0      # real, correct-sign signal


def test_ndvi_graceful_without_satellite_data():
    """include_ndvi on a DB with no NDVI rows must not crash or invent signal."""
    db = Path(tempfile.mkdtemp(prefix="ndvi0_")) / "farmrisk.db"
    build_database(db_path=db, overwrite=True)   # MOCK only, no remote_sensing_features
    base, _ = fit_index(db_path=db, yield_source="MOCK", climate_source="MOCK",
                        include_ndvi=False)
    withn, _ = fit_index(db_path=db, yield_source="MOCK", climate_source="MOCK",
                         include_ndvi=True)
    # No satellite coverage -> shortfall is all zeros -> coefficient pinned to 0.
    assert withn.coefficients["ndvi_shortfall"] == 0.0
    assert withn.r2_detrended == pytest.approx(base.r2_detrended, abs=1e-6)


# --------------------------------------------------------------------------- #
# Loss model price resolution
# --------------------------------------------------------------------------- #

def test_loss_model_uses_real_price_when_present():
    db = Path(tempfile.mkdtemp(prefix="price_")) / "farmrisk.db"
    build_database(db_path=db, overwrite=True)
    exp = AssetExposure("A", 1, "winter_wheat", 350.0, 2026)

    # No price table yet -> constant.
    m = ProbabilisticLossModel(LossModelParameters(n_simulations=2000))
    r0 = m.simulate(exp, db_path=db)
    assert r0.provenance["price_source"] == "constant"
    assert r0.provenance["price_cad_per_t"] == pytest.approx(285.0, abs=1e-6)

    # Load a real price of 360 CAD/t, then re-price.
    write_prices(db, pd.DataFrame([{"crop_id": "winter_wheat", "price_year": 2025,
                                    "price_cad_per_t": 360.0}]))
    r1 = m.simulate(exp, db_path=db)
    assert r1.provenance["price_source"] == "commodity_prices"
    assert r1.provenance["price_cad_per_t"] == pytest.approx(360.0, abs=1e-6)
    # A higher price raises the sum insured / expected revenue.
    assert r1.sum_insured_cad > r0.sum_insured_cad


def test_loss_model_can_disable_market_price():
    db = Path(tempfile.mkdtemp(prefix="price2_")) / "farmrisk.db"
    build_database(db_path=db, overwrite=True)
    write_prices(db, pd.DataFrame([{"crop_id": "winter_wheat", "price_year": 2025,
                                    "price_cad_per_t": 999.0}]))
    exp = AssetExposure("A", 1, "winter_wheat", 350.0, 2026)
    m = ProbabilisticLossModel(LossModelParameters(n_simulations=1500, use_market_price=False))
    r = m.simulate(exp, db_path=db)
    assert r.provenance["price_source"] == "constant"     # DB price ignored by request
