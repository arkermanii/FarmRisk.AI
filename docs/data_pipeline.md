# FarmRisk.AI — Real-Data Pipeline

This document describes how the engine moves from the synthetic `MOCK` panel to
**real** data, starting with weather. The design is a set of scheduled
connectors that each pull a source, clean and validate it, and land it in
`farmrisk.db` under an explicit `data_source` provenance tag — so real and
synthetic rows coexist and are never silently mixed.

## Stage 1 (built): weather — `OPEN-METEO`

`src/ingestion/connectors/weather_openmeteo.py` fetches real daily weather for a
field from [Open-Meteo](https://open-meteo.com), a free service (no API key)
that serves **ERA5 reanalysis** for the historical archive and forecasts for
recent/future days. It supplies the two variables the engine needs — air
temperature and **volumetric soil moisture** — plus precipitation, ET0 and
snowfall.

### What it does

1. Builds the request (`build_archive_url` / `build_forecast_url`).
2. Fetches JSON — the only network step (`fetch_json`).
3. Parses to a tidy daily frame; hourly soil moisture is averaged to daily.
4. **Cleans and validates**: nulls out physically impossible values, linearly
   interpolates only short gaps (≤ 2 days), and reports the residual long gaps —
   it never invents a week of weather.
5. Aggregates daily → the seasonal `climate_indices_historical` schema, one row
   per crop year over the growing-season window.
6. Idempotently upserts into `farmrisk.db` tagged `data_source = 'OPEN-METEO'`.

### Run it live

```bash
# Backfill 20 years for the Huron pilot unit (unit_id 1, centroid 43.70, -81.55):
python -m src.ingestion.connectors.weather_openmeteo \
    --lat 43.70 --lon -81.55 --unit-id 1 \
    --start 2004-01-01 --end 2024-12-31 --db data/farmrisk.db --verbose

# Preview without writing:
python -m src.ingestion.connectors.weather_openmeteo \
    --lat 43.70 --lon -81.55 --unit-id 1 --start 2023-01-01 --end 2024-12-31 --dry-run -v
```

The command prints the years covered, rows written, and a data-quality summary
(days fetched, long-gap days remaining).

### Schedule the nightly refresh

The archive lags a few days, so the nightly job uses the forecast endpoint for
the trailing window. Example `crontab` entry (2:15am daily):

```cron
15 2 * * * cd /app && /opt/venv/bin/python -m src.ingestion.connectors.weather_openmeteo \
    --lat 43.70 --lon -81.55 --unit-id 1 --recent-days 10 --db /data/farmrisk.db >> /var/log/farmrisk_weather.log 2>&1
```

Run one such line per insured unit (or loop over units in a small wrapper).

### After weather lands: recalibrate

Once real weather is in, re-run calibration and the back-test against it to get a
**real** basis-risk R² (replace the provenance tags accordingly):

```bash
python -m src.pricing.calibration --db data/farmrisk.db \
    --yield-source OMAFRA --climate-source OPEN-METEO --include-twin -v
```

## Option: native Copernicus CDS (`ERA5-Land`) connector

If you have a Copernicus Climate Data Store account and `~/.cdsapirc` key file
(the official ERA5/ERA5-Land source), a native connector using the `cdsapi`
Python package can pull NetCDF directly from the authoritative source and write
under the existing `ERA5-Land` provenance tag. This is heavier (NetCDF download +
`xarray` processing, requests can queue for minutes) but is the reference-grade
path. Open-Meteo is the zero-setup way to get the *same underlying ERA5 data*
immediately; the CDS connector is worth adding when you need the official source
of record, more variables, or a specific ERA5-Land grid. Ask to have it built.

## Stage 2 (built): yields — `STATCAN`

`src/ingestion/connectors/yields_statcan.py` pulls real crop yields and areas
from the [Statistics Canada Web Data Service](https://www.statcan.gc.ca/en/developers/wds)
(free, no key) so the calibration anchor auto-refreshes each season, rather than
depending on the manually downloaded OMAFRA CSV. County-level OMAFRA yields are
already loaded statically (`data_source='OMAFRA'`); this connector adds the live
StatCan feed (`data_source='STATCAN'`) alongside it.

StatCan publishes each series as a numbered *vector*. Map each unit to its yield
/ seeded-area / harvested-area vectors, then the connector fetches, cleans,
unit-converts (kg/ha or bu/ac → t/ha; acres → ha), derives production and the
per-unit detrended anomaly, and idempotently upserts.

```bash
# unit_id : yield_vector : seeded_vector : harvested_vector
python -m src.ingestion.connectors.yields_statcan \
    --map "1:32164132:32164000:32164066" \
    --map "2:32164140:32164008:32164074" \
    --latest 21 --yield-unit kg_per_ha --db data/farmrisk.db --verbose
```

Finding vector IDs: open table **32-10-0359** ("Estimated areas, yield,
production of principal field crops") on statcan.gc.ca, filter to your
province / crop / measure, and copy the vector number shown for each series.
Refresh once per season (e.g. a monthly cron in the harvest window).

After yields land, calibrate real-on-real:

```bash
python -m src.pricing.calibration --db data/farmrisk.db \
    --yield-source STATCAN --climate-source OPEN-METEO --include-twin -v
```

## Stage 3 (built): satellite crop health — `SENTINEL-HUB`

`src/ingestion/connectors/satellite_sentinel.py` derives a field's seasonal
**vegetation health** from Sentinel-2 imagery — without the platform downloading
or processing any rasters. The Copernicus Sentinel Hub *Statistical API* runs an
NDVI evalscript server-side over the field polygon and returns per-interval
statistics; the connector cleans cloud-obscured scenes, aggregates to seasonal
features (peak / mean / integrated NDVI, flowering NDVI, VCI, NDVI anomaly), and
writes them to a `remote_sensing_features` table (created on first run) tagged
`SENTINEL-HUB`. These features can catch stress that weather alone misses — a
field can look fine on a weather map yet be visibly struggling from space.

### Setup (one-time)

Create a free account at [dataspace.copernicus.eu](https://dataspace.copernicus.eu),
generate an OAuth client (client id + secret), and export:

```bash
export SH_CLIENT_ID=...  SH_CLIENT_SECRET=...
```

### Run

```bash
python -m src.ingestion.connectors.satellite_sentinel \
    --geojson field_huron.json --unit-id 1 \
    --start 2018-01-01 --end 2024-12-31 --db data/farmrisk.db --verbose
```

`field_huron.json` is a GeoJSON Polygon of the field boundary. Sentinel-2 goes
back to ~2017; refresh weekly during the growing season.

> Unlike weather and yields, this source needs an account and credentials — but
> the imagery is processed on Copernicus servers, so **your machine never needs
> GPU/raster compute.** That is the deliberate design choice that makes satellite
> tractable here.

## Stage 4 (built): commodity prices — `STATCAN`

`src/ingestion/connectors/prices_statcan.py` closes the revenue loop: income =
yield × **price**. It pulls real farm crop prices from the same free StatCan WDS
used for yields (reusing that connector's tested network + parse layer), collapses
monthly points to an annual price per crop-year, converts units (CAD/bu → CAD/t),
and writes a `commodity_prices` table. A `latest_price()` getter lets the pricing
and loss models read the real price instead of the hardcoded 285 CAD/t constant —
and it degrades gracefully to that constant if the table is absent.

```bash
python -m src.ingestion.connectors.prices_statcan \
    --map "winter_wheat:1234567" --price-unit cad_per_t --latest 21 \
    --db data/farmrisk.db --verbose
```

Finding vector IDs: table **32-10-0077** ("Farm product prices, crops and
livestock") on statcan.gc.ca. Refresh monthly.

Wiring into the engine (optional next step): replace the constant in
`src/pricing/loss_model.py` with `latest_price(db_path, crop_id, coverage_year)`.

## Pipeline status

| Stage | Source | Provenance | Setup |
|---|---|---|---|
| Weather | Open-Meteo (ERA5) | `OPEN-METEO` | none |
| Yields | StatCan WDS / OMAFRA | `STATCAN` / `OMAFRA` | vector IDs |
| Satellite crop health | Copernicus Sentinel Hub | `SENTINEL-HUB` | free account + OAuth |
| Prices | StatCan WDS | `STATCAN` | vector IDs |

All four connectors follow the same shape (separated network step, offline
tests), tag every row with `data_source`, and write idempotently.

## Database note

The pilot uses SQLite (`farmrisk.db`). For multiple insured assets, live feeds
and concurrent API traffic, migrate to **Postgres + PostGIS** (native geospatial
types, concurrent writes). The schema, provenance tags and connector logic carry
over unchanged — only the connection layer changes.

## Provenance discipline

Every row carries a `data_source` tag. Analytical and pricing code must pin the
source explicitly (e.g. `WHERE data_source = 'OPEN-METEO'`) and must never mix
`MOCK` with real rows in a single fit — see the *Downstream Consumption
Contract* in `data_dictionary.md`.
