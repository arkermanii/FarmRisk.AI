"""
Offline tests for the StatCan commodity-prices connector.

Reuses the WDS parse layer; the network is bypassed with a synthetic monthly
price response. Covers annual aggregation, unit conversion, range cleaning,
idempotent write, the latest_price getter, and end-to-end injection.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pytest

from src.ingestion.connectors.prices_statcan import (
    CropPriceVector, build_price_request, aggregate_annual, clean_validate,
    write_prices, latest_price, run_connector, DEFAULT_FALLBACK_PRICE,
)
from src.ingestion.connectors.yields_statcan import parse_vectors

CROPS = [CropPriceVector(crop_id="winter_wheat", price_vector=555)]


def _monthly_response(bad=False):
    dps = []
    # Monthly CAD/t prices across 3 years, drifting up.
    base = {2021: 260, 2022: 300, 2023: 330}
    for year, lvl in base.items():
        for month in range(1, 13):
            val = lvl + (month - 6.5) * 2    # seasonality symmetric -> annual mean == lvl
            dps.append({"refPer": f"{year}-{month:02d}-01", "value": val})
    if bad:
        dps.append({"refPer": "2020-01-01", "value": 9999})   # out-of-range annual
    return [{
        "status": "SUCCESS",
        "object": {"responseStatusCode": 0, "vectorId": 555, "vectorDataPoint": dps},
    }]


@pytest.fixture(scope="module")
def db() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="farmrisk_px_"))
    return tmp / "farmrisk.db"        # table is created by the connector on write


def test_request_lists_vectors():
    url, body = build_price_request(CROPS, latest_n=21)
    assert body == [{"vectorId": 555, "latestN": 21}]


def test_annual_aggregation_and_units():
    parsed = parse_vectors(_monthly_response(bad=False))
    annual = aggregate_annual(parsed, CROPS, price_unit="cad_per_t", how="mean")
    assert set(annual["crop_year" if "crop_year" in annual else "price_year"]) == {2021, 2022, 2023}
    row2022 = annual[annual["price_year"] == 2022].iloc[0]
    assert row2022["price_cad_per_t"] == pytest.approx(300.0, abs=1e-6)  # monthly mean
    assert row2022["crop_id"] == "winter_wheat"


def test_bushel_conversion():
    parsed = parse_vectors([{
        "status": "SUCCESS",
        "object": {"vectorId": 555, "vectorDataPoint": [
            {"refPer": "2022-06-01", "value": 8.0}]},   # 8 CAD/bu
    }])
    annual = aggregate_annual(parsed, CROPS, price_unit="cad_per_bu_wheat")
    # 8 CAD/bu * 36.7437 ~ 294 CAD/t
    assert annual.iloc[0]["price_cad_per_t"] == pytest.approx(8.0 * 36.7437, abs=0.1)


def test_clean_drops_out_of_range():
    parsed = parse_vectors(_monthly_response(bad=True))
    annual = aggregate_annual(parsed, CROPS)
    cleaned, report = clean_validate(annual)
    assert report.to_dict()["dropped_out_of_range"] >= 1
    assert cleaned["price_cad_per_t"].between(50, 2000).all()


def test_write_idempotent_and_latest_price(db):
    parsed = parse_vectors(_monthly_response(bad=False))
    cleaned, _ = clean_validate(aggregate_annual(parsed, CROPS))
    n1 = write_prices(db, cleaned)
    n2 = write_prices(db, cleaned)
    assert n1 == n2 == 3
    conn = sqlite3.connect(str(db))
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM commodity_prices").fetchone()[0]
    finally:
        conn.close()
    assert cnt == 3
    # Getter returns the most recent real price...
    assert latest_price(db, "winter_wheat") == pytest.approx(330.0, abs=1e-6)
    assert latest_price(db, "winter_wheat", on_or_before_year=2021) == pytest.approx(260.0, abs=1e-6)
    # ...and falls back gracefully for unknown crops / missing table.
    assert latest_price(db, "grapevine") == DEFAULT_FALLBACK_PRICE
    assert latest_price(Path("/nonexistent.db"), "winter_wheat") == DEFAULT_FALLBACK_PRICE


def test_run_connector_offline(db):
    res = run_connector(CROPS, db_path=db, fetch_fn=lambda url, body: _monthly_response(bad=True))
    assert res.rows_written == 3
    assert res.quality["crops"] == ["winter_wheat"]
    assert res.quality["dropped_out_of_range"] >= 1
