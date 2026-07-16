"""
Tests for the digital-twin downscaler + its incremental value in calibration.

The key test is a controlled experiment: on a panel whose yield is genuinely
driven by non-linear heat x moisture compounding, wiring the twin into the
calibration must lift the detrended R^2 across the 0.8 basis-risk target that the
linear index cannot reach. A negative-control test confirms the twin adds ~nothing
when the data-generating process is purely linear (no false signal).
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.ingestion.database_initializer import build_database
from src.ingestion.schema_migration import apply_migration
from src.ingestion.weather_downscaler import downscale_season, downscaled_stats
from src.pricing.calibration import fit_index, twin_compounding_feature
from src.pricing.twin_experiment import run_experiment, build_compounding_panel, SYNTH_SOURCE
import pandas as pd


# --------------------------------------------------------------------------- #
# Downscaler
# --------------------------------------------------------------------------- #

def test_downscaler_reproduces_aggregates():
    row = {"gdd_base0_c": 1500.0, "heat_stress_days_gt30": 10,
           "mean_soil_moisture_vol": 0.26, "min_soil_moisture_vol": 0.17}
    stats = downscaled_stats(row, "winter_wheat", 1, 2015)
    # Heat-day count and soil mean are reproduced (near-)exactly.
    assert stats["heat_days_reconstructed"] == 10
    assert stats["soil_mean_reconstructed"] == pytest.approx(0.26, abs=1e-3)
    # GDD is reconstructed to within ~15% (heat injection raises it slightly).
    assert 0.85 < stats["gdd_reconstructed"] / stats["gdd_target"] < 1.2


def test_downscaler_is_deterministic():
    row = {"gdd_base0_c": 1480.0, "heat_stress_days_gt30": 8,
           "mean_soil_moisture_vol": 0.27, "min_soil_moisture_vol": 0.19}
    a = downscale_season(row, "winter_wheat", 2, 2010)
    b = downscale_season(row, "winter_wheat", 2, 2010)
    assert np.allclose(a[1], b[1]) and np.allclose(a[2], b[2])


def test_twin_feature_higher_for_hot_dry():
    mild = {"gdd_base0_c": 1450.0, "heat_stress_days_gt30": 1,
            "mean_soil_moisture_vol": 0.31, "min_soil_moisture_vol": 0.27}
    harsh = {"gdd_base0_c": 1550.0, "heat_stress_days_gt30": 14,
             "mean_soil_moisture_vol": 0.19, "min_soil_moisture_vol": 0.10}
    df = pd.DataFrame([{**mild, "unit_id": 1, "crop_year": 2011},
                       {**harsh, "unit_id": 1, "crop_year": 2012}])
    feat = twin_compounding_feature(df, "winter_wheat")
    assert feat[1] > feat[0]                     # compounding rises with hot+dry
    assert np.all(feat >= 0.0) and np.all(feat <= 1.0)


# --------------------------------------------------------------------------- #
# Controlled value experiment
# --------------------------------------------------------------------------- #

def test_twin_lifts_r2_on_compounding_panel():
    db = Path(tempfile.mkdtemp(prefix="twin_val_")) / "synth.db"
    res = run_experiment(db, comp_strength=5.0, noise_sd=0.07)
    # The linear index cannot reach target; the twin pushes it across 0.8.
    assert res.r2_linear < 0.80
    assert res.r2_with_twin > 0.80
    assert res.r2_uplift > 0.10
    assert res.twin_coefficient > 0.0


def test_twin_is_neutral_on_linear_data():
    """Negative control: on purely linear (MOCK) yields the twin adds ~nothing."""
    db = Path(tempfile.mkdtemp(prefix="twin_neg_")) / "farmrisk.db"
    build_database(db_path=db, overwrite=True)
    apply_migration(db_path=db, seed=True)
    linear, _ = fit_index(db_path=db, yield_source="MOCK", climate_source="MOCK",
                          include_twin=False)
    with_twin, _ = fit_index(db_path=db, yield_source="MOCK", climate_source="MOCK",
                            include_twin=True)
    # No meaningful uplift; the NNLS fit does not manufacture a spurious signal.
    assert with_twin.r2_detrended <= linear.r2_detrended + 0.05
