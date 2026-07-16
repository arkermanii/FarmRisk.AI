"""
Offline tests for the Open-Meteo weather connector.

The network layer (``fetch_json``) is bypassed with a synthetic Open-Meteo
response, so the full pipeline — parse -> clean/validate -> aggregate -> DB
write — is exercised without touching the internet. This mirrors exactly what
happens live; only the bytes' origin differs.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.database_initializer import build_database
from src.ingestion.connectors.weather_openmeteo import (
    FetchSpec, parse_daily, clean_validate, aggregate_seasonal,
    write_climate_indices, run_connector, build_archive_url, SCHEMA_COLUMNS,
)


# --------------------------------------------------------------------------- #
# Synthetic Open-Meteo response (shape-accurate)
# --------------------------------------------------------------------------- #

def _synthetic_response(start="2020-01-01", end="2021-12-31", inject_bad=True) -> dict:
    days = pd.date_range(start, end, freq="D")
    doy = days.dayofyear.to_numpy()
    rng = np.random.default_rng(0)
    # Seasonal temperature arch + noise.
    tmean = 10.0 + 14.0 * np.sin((doy - 100) / 365.0 * 2 * np.pi) + rng.normal(0, 2, len(days))
    tmax = tmean + 6.0
    tmin = tmean - 6.0
    precip = np.clip(rng.gamma(1.2, 3.0, len(days)) - 1.0, 0, None)
    snow = np.where(tmean < 0, rng.gamma(1.0, 2.0, len(days)), 0.0)
    et0 = np.clip(0.2 * np.maximum(tmean, 0) + rng.normal(0.5, 0.2, len(days)), 0, None)

    tmax_l = [round(float(x), 1) for x in tmax]
    tmin_l = [round(float(x), 1) for x in tmin]
    tmean_l = [round(float(x), 1) for x in tmean]
    precip_l = [round(float(x), 1) for x in precip]
    snow_l = [round(float(x), 1) for x in snow]
    et0_l = [round(float(x), 2) for x in et0]

    if inject_bad:
        tmax_l[10] = None            # missing value
        tmax_l[11] = None            # 2-day gap (interpolatable)
        tmin_l[50] = -999.0          # out-of-range sentinel
        precip_l[80] = None          # single-day gap (interpolatable)
        for k in range(200, 210):    # a 10-day precip gap (too long to fill)
            precip_l[k] = None

    # Hourly soil moisture (volumetric 0..1), one value per hour.
    hours = pd.date_range(start + " 00:00", end + " 23:00", freq="h")
    hdoy = hours.dayofyear.to_numpy()
    sm = np.clip(0.30 - 0.08 * np.sin((hdoy - 150) / 365.0 * 2 * np.pi)
                 + rng.normal(0, 0.01, len(hours)), 0.05, 0.55)

    return {
        "latitude": 43.7, "longitude": -81.55,
        "daily": {
            "time": [d.strftime("%Y-%m-%d") for d in days],
            "temperature_2m_max": tmax_l,
            "temperature_2m_min": tmin_l,
            "temperature_2m_mean": tmean_l,
            "precipitation_sum": precip_l,
            "snowfall_sum": snow_l,
            "et0_fao_evapotranspiration": et0_l,
        },
        "hourly": {
            "time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
            "soil_moisture_0_to_7cm": [round(float(x), 3) for x in sm],
        },
    }


@pytest.fixture(scope="module")
def db() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="farmrisk_om_"))
    path = tmp / "farmrisk.db"
    build_database(db_path=path, overwrite=True)   # gives spatial_units 1..3
    return path


# --------------------------------------------------------------------------- #
# URL
# --------------------------------------------------------------------------- #

def test_archive_url_has_required_params():
    url = build_archive_url(FetchSpec(43.7, -81.55, "2020-01-01", "2020-12-31"))
    assert "archive-api.open-meteo.com" in url
    assert "latitude=43.7000" in url and "longitude=-81.5500" in url
    assert "temperature_2m_max" in url and "soil_moisture_0_to_7cm" in url


# --------------------------------------------------------------------------- #
# Parse + clean
# --------------------------------------------------------------------------- #

def test_parse_and_clean_flags_issues():
    raw = _synthetic_response(inject_bad=True)
    daily = parse_daily(raw)
    assert {"date", "tmax_c", "tmin_c", "tmean_c", "precip_mm",
            "soil_moisture_vol"}.issubset(daily.columns)
    assert daily["soil_moisture_vol"].notna().all()   # hourly -> daily join worked

    cleaned, report = clean_validate(daily)
    r = report.to_dict()
    assert r["out_of_range_nulled"]["tmin_c"] >= 1     # the -999 sentinel caught
    assert r["missing_before_fill"]["tmax_c"] >= 2     # injected nulls seen
    assert r["long_gap_days_remaining"] >= 10          # the 10-day gap not invented
    # The short 2-day tmax gap should have been interpolated away.
    assert r["short_gaps_interpolated"]["tmax_c"] >= 2


# --------------------------------------------------------------------------- #
# Aggregate
# --------------------------------------------------------------------------- #

def test_aggregate_produces_schema_rows():
    raw = _synthetic_response(inject_bad=False)
    daily, _ = clean_validate(parse_daily(raw))
    seasonal = aggregate_seasonal(daily, "winter_wheat")
    assert set(seasonal["crop_year"]) == {2020, 2021}
    needed = {c for c in SCHEMA_COLUMNS if c not in ("unit_id", "data_source")}
    assert needed.issubset(seasonal.columns)
    # Physical sanity on the real-style aggregates.
    row = seasonal.iloc[0]
    assert 500 < row["gdd_base0_c"] < 5000
    assert 0.0 <= row["mean_soil_moisture_vol"] <= 1.0
    assert row["min_soil_moisture_vol"] <= row["mean_soil_moisture_vol"] + 1e-9
    assert row["heat_stress_days_gt30"] >= 0
    assert seasonal[list(needed)].isna().sum().sum() == 0   # no NaNs reach the DB


# --------------------------------------------------------------------------- #
# Write + idempotency + end-to-end
# --------------------------------------------------------------------------- #

def test_write_is_idempotent(db):
    raw = _synthetic_response(inject_bad=False)
    daily, _ = clean_validate(parse_daily(raw))
    seasonal = aggregate_seasonal(daily, "winter_wheat")
    n1 = write_climate_indices(db, seasonal, unit_id=1)
    n2 = write_climate_indices(db, seasonal, unit_id=1)
    assert n1 == n2 == 2
    conn = sqlite3.connect(str(db))
    try:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM climate_indices_historical WHERE data_source='OPEN-METEO' AND unit_id=1"
        ).fetchone()[0]
    finally:
        conn.close()
    assert cnt == 2                       # idempotent: not duplicated


def test_run_connector_offline_injection(db):
    raw = _synthetic_response(inject_bad=True)
    spec = FetchSpec(43.7, -81.55, "2020-01-01", "2021-12-31", "winter_wheat")
    res = run_connector(spec, unit_id=2, db_path=db, fetch_fn=lambda url: raw)
    assert res.rows_written == 2
    assert res.seasonal_years == [2020, 2021]
    assert res.quality["long_gap_days_remaining"] >= 10   # honesty preserved end-to-end
