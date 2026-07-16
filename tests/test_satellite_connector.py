"""
Offline tests for the Sentinel Hub satellite (NDVI) connector.

The OAuth and Statistical-API network calls are bypassed with a synthetic
Statistical-API response, so parse -> clean -> aggregate -> DB write runs without
the internet. The response shape matches Sentinel Hub's real payload.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.database_initializer import build_database
from src.ingestion.connectors.satellite_sentinel import (
    SatelliteSpec, SentinelConfig, build_statistics_request, parse_statistics,
    clean_validate, aggregate_seasonal, write_features, run_connector,
)

POLY = {"type": "Polygon", "coordinates": [[
    [-81.60, 43.68], [-81.58, 43.68], [-81.58, 43.70], [-81.60, 43.70], [-81.60, 43.68]]]}


def _interval(date_from, mean, vmin, vmax, sample=100, nodata=0):
    return {
        "interval": {"from": f"{date_from}T00:00:00Z", "to": f"{date_from}T00:00:00Z"},
        "outputs": {"ndvi": {"bands": {"B0": {"stats": {
            "mean": mean, "min": vmin, "max": vmax,
            "sampleCount": sample, "noDataCount": nodata,
        }}}}},
    }


def _synthetic_response(bad=False):
    data = []
    for year in (2022, 2023):
        # A green-up -> peak -> senescence NDVI arc across the growing season.
        for doy, ndvi in [(90, 0.25), (140, 0.55), (165, 0.72), (200, 0.60), (240, 0.35)]:
            d = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1)
            data.append(_interval(d.strftime("%Y-%m-%d"), ndvi, ndvi - 0.1, ndvi + 0.1))
    if bad:
        # A cloud-obscured scene (mostly no-data) and an impossible NDVI.
        data.append(_interval("2022-06-15", 0.5, 0.4, 0.6, sample=100, nodata=95))  # cloudy
        data.append(_interval("2023-06-15", 3.0, 2.9, 3.1, sample=100, nodata=0))   # out of range
    return {"status": "OK", "data": data}


@pytest.fixture(scope="module")
def db() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="farmrisk_sat_"))
    path = tmp / "farmrisk.db"
    build_database(db_path=path, overwrite=True)
    return path


# --------------------------------------------------------------------------- #
# Config / request
# --------------------------------------------------------------------------- #

def test_config_from_env_requires_credentials():
    with pytest.raises(RuntimeError):
        SentinelConfig.from_env({})
    cfg = SentinelConfig.from_env({"SH_CLIENT_ID": "a", "SH_CLIENT_SECRET": "b"})
    assert cfg.client_id == "a" and cfg.base_url.startswith("https://")


def test_statistics_request_has_ndvi_evalscript():
    spec = SatelliteSpec(POLY, "2022-01-01", "2023-12-31")
    body = build_statistics_request(spec)
    assert body["input"]["bounds"]["geometry"]["type"] == "Polygon"
    assert "NDVI" in body["aggregation"]["evalscript"] or "ndvi" in body["aggregation"]["evalscript"]
    assert body["input"]["data"][0]["type"] == "sentinel-2-l2a"


# --------------------------------------------------------------------------- #
# Parse / clean
# --------------------------------------------------------------------------- #

def test_parse_and_clean_drops_bad_scenes():
    parsed = parse_statistics(_synthetic_response(bad=True))
    assert len(parsed) == 12                       # 10 good + 2 bad
    cleaned, report = clean_validate(parsed)
    r = report.to_dict()
    assert r["dropped_cloudy_or_empty"] >= 1        # the 95% no-data scene
    assert r["dropped_out_of_range"] >= 1           # the NDVI=3.0 scene
    assert cleaned["ndvi_mean"].between(-1, 1).all()


# --------------------------------------------------------------------------- #
# Aggregate
# --------------------------------------------------------------------------- #

def test_aggregate_seasonal_features():
    cleaned, _ = clean_validate(parse_statistics(_synthetic_response(bad=False)))
    seasonal = aggregate_seasonal(cleaned, "winter_wheat")
    assert set(seasonal["crop_year"]) == {2022, 2023}
    row = seasonal.iloc[0]
    assert row["peak_ndvi"] == pytest.approx(0.72, abs=1e-6)
    assert 0 <= row["mean_growing_ndvi"] <= 1
    assert row["min_ndvi"] <= row["mean_growing_ndvi"] <= row["peak_ndvi"]
    assert 0 <= row["vci"] <= 100
    assert row["integrated_ndvi"] > 0


# --------------------------------------------------------------------------- #
# Write / end-to-end
# --------------------------------------------------------------------------- #

def test_write_idempotent_and_creates_table(db):
    cleaned, _ = clean_validate(parse_statistics(_synthetic_response(bad=False)))
    seasonal = aggregate_seasonal(cleaned, "winter_wheat")
    n1 = write_features(db, seasonal, unit_id=1)
    n2 = write_features(db, seasonal, unit_id=1)
    assert n1 == n2 == 2
    conn = sqlite3.connect(str(db))
    try:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM remote_sensing_features WHERE data_source='SENTINEL-HUB' AND unit_id=1"
        ).fetchone()[0]
    finally:
        conn.close()
    assert cnt == 2                                 # idempotent


def test_run_connector_offline_injection(db):
    spec = SatelliteSpec(POLY, "2022-01-01", "2023-12-31", "winter_wheat")
    res = run_connector(spec, unit_id=2, db_path=db,
                        stats_fn=lambda body: _synthetic_response(bad=True))
    assert res.rows_written == 2
    assert res.seasonal_years == [2022, 2023]
    assert res.quality["dropped_cloudy_or_empty"] >= 1
