"""
Offline tests for the StatCan yields connector.

The WDS network call is bypassed with a synthetic vector response, so the whole
pipeline — parse -> combine/convert -> clean -> derive -> DB write — runs without
the internet. Shapes match the real WDS ``getDataFromVectorsAndLatestNPeriods``
payload.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pytest

from src.ingestion.database_initializer import build_database
from src.ingestion.connectors.yields_statcan import (
    UnitVectors, build_vectors_request, parse_vectors, combine_series,
    clean_validate, derive_and_write, run_connector, SCHEMA_COLUMNS,
)


# Vector ids: unit 1 -> yield 100, seeded 101, harvested 102.
UNITS = [UnitVectors(unit_id=1, yield_vector=100, seeded_vector=101, harvested_vector=102)]


def _vector_obj(vec, values_by_year):
    return {
        "status": "SUCCESS",
        "object": {
            "responseStatusCode": 0, "vectorId": vec,
            "vectorDataPoint": [
                {"refPer": f"{y}-01-01", "value": v} for y, v in values_by_year.items()
            ],
        },
    }


def _synthetic_response(bad=False):
    yrs = range(2018, 2023)
    yields = {y: 3200 + 40 * (y - 2018) for y in yrs}          # kg/ha, rising trend
    seeded = {y: 50000 for y in yrs}                            # ha
    harvested = {y: 48000 for y in yrs}                        # ha
    if bad:
        yields[2020] = 99999                                   # out-of-range (→ 100 t/ha)
        harvested[2021] = 90000                                # harvested > seeded (invalid)
    resp = [
        _vector_obj(100, yields),
        _vector_obj(101, seeded),
        _vector_obj(102, harvested),
    ]
    if bad:
        resp.append({"status": "FAILED", "object": {"vectorId": 999}})  # ignored
    return resp


@pytest.fixture(scope="module")
def db() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="farmrisk_sc_"))
    path = tmp / "farmrisk.db"
    build_database(db_path=path, overwrite=True)
    return path


# --------------------------------------------------------------------------- #
# Request + parse
# --------------------------------------------------------------------------- #

def test_request_lists_all_vectors():
    url, body = build_vectors_request(UNITS, latest_n=21)
    assert "getDataFromVectorsAndLatestNPeriods" in url
    ids = sorted(b["vectorId"] for b in body)
    assert ids == [100, 101, 102]
    assert all(b["latestN"] == 21 for b in body)


def test_parse_skips_failed_vectors():
    df = parse_vectors(_synthetic_response(bad=True))
    assert set(df["vector"]) == {100, 101, 102}       # the FAILED vector 999 dropped
    assert df["year"].min() == 2018 and df["year"].max() == 2022


# --------------------------------------------------------------------------- #
# Combine + convert + clean
# --------------------------------------------------------------------------- #

def test_combine_converts_units():
    parsed = parse_vectors(_synthetic_response(bad=False))
    combined = combine_series(parsed, UNITS, yield_unit="kg_per_ha", area_unit="ha")
    row = combined[combined["crop_year"] == 2018].iloc[0]
    assert row["yield_t_ha"] == pytest.approx(3.2, abs=1e-6)   # 3200 kg/ha -> 3.2 t/ha
    assert row["planted_area_ha"] == 50000
    assert row["harvested_area_ha"] == 48000


def test_clean_drops_bad_rows():
    parsed = parse_vectors(_synthetic_response(bad=True))
    combined = combine_series(parsed, UNITS)
    cleaned, report = clean_validate(combined)
    r = report.to_dict()
    assert r["dropped_out_of_range"] >= 2      # the 100 t/ha year AND harvested>seeded year
    # Surviving rows are all physically sane.
    assert cleaned["yield_t_ha"].between(0.3, 15.0).all()
    assert (cleaned["harvested_area_ha"] <= cleaned["planted_area_ha"] * 1.02 + 1).all()


# --------------------------------------------------------------------------- #
# Derive + write + end-to-end
# --------------------------------------------------------------------------- #

def test_derive_and_write_idempotent(db):
    parsed = parse_vectors(_synthetic_response(bad=False))
    cleaned, _ = clean_validate(combine_series(parsed, UNITS))
    n1 = derive_and_write(cleaned, db, write=True)
    n2 = derive_and_write(cleaned, db, write=True)
    assert n1 == n2 == 5
    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute(
            "SELECT yield_t_ha, production_t, detrended_yield_t_ha FROM historical_yields "
            "WHERE data_source='STATCAN' AND unit_id=1"
        ).fetchall()
        cnt = len(rows)
    finally:
        conn.close()
    assert cnt == 5                                   # idempotent, not duplicated
    for y, prod, det in rows:
        assert prod == pytest.approx(y * 48000, rel=1e-3)   # production = yield * harvested


def test_run_connector_offline(db):
    res = run_connector(
        UNITS, db_path=db, latest_n=21, yield_unit="kg_per_ha",
        fetch_fn=lambda url, body: _synthetic_response(bad=True),
    )
    assert res.rows_written >= 3                      # sane rows survived cleaning
    assert res.quality["dropped_out_of_range"] >= 2
    assert 1 in res.quality["units"]
