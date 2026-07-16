<p align="center">
  <img src="src/webui/logo.png" alt="FarmRisk.AI" width="130" />
</p>

<h1 align="center">FarmRisk.AI</h1>
<p align="center"><b>Parametric Agricultural Risk Engine</b></p>

An actuarial-grade risk engine for **parametric crop insurance**: it scores a
field's resilience to climate shocks, prices a premium, and produces an auditable
transparency report — served as an API-first microservice with a real-time data
pipeline.

> **Project status:** research prototype. The engine, pipeline, API and tests are
> fully implemented and tested, but the bundled database is **synthetic / sample
> data**. It is a working demonstration of the architecture, not a system that has
> priced real policies. Real data flows in through the connectors in
> `src/ingestion/connectors/` once you supply credentials (see the data pipeline).

## What it does

Given a field boundary (GeoJSON polygon), crop and planting date, FarmRisk.AI:

1. **Scores risk** — a non-stationary Monte-Carlo loss model produces a
   probabilistic loss distribution and a 0–100 resilience score, with an
   Extreme-Value-Theory (GPD) tail for rare-but-severe years.
2. **Prices a premium** — `Gross = (ExpectedLoss × RiskFactor) + Expenses +
   Margin`, where the risk factor prices tail, basis, parameter and **portfolio
   tail-dependence** risk (a Gumbel copula).
3. **Explains itself** — every quote is backed by an immutable, hash-chained
   audit record and a client-facing PDF **Transparency Report**.

Basis risk — the gap between the modelled index and actual farm yields — is
measured explicitly (`ε = |Y_actual − Y_index|`) and calibrated toward an
`R² > 0.8` target via a back-testing harness.

## Architecture

```
Real data sources                Engine                         Interfaces
────────────────────             ─────────────────────          ──────────────
weather  (Open-Meteo/ERA5)  ┐    biophysical digital twin       FastAPI service
yields   (StatCan/OMAFRA)   ├──▶ multi-factor calibration  ──▶  /v1/risk-score
satellite(Sentinel Hub NDVI)┤    probabilistic loss (EVT)       /v1/quote
prices   (StatCan)          ┘    actuarial pricing (copula)     /v1/audit-log/{id}
                                 immutable audit log            web UI (src/webui)
```

## Repository layout

```
src/
  ingestion/        data loaders, schema, weather downscaler
    connectors/     real-data connectors (weather, yields, satellite, prices)
  engine/           biophysical digital twin (GDD phenology + compounding stress)
  pricing/          loss model, EVT, pricing engine, calibration, back-testing
  api/              FastAPI app, auth, audit log, transparency report
  webui/            single-file browser UI (demo + live modes)
  analytics/        dashboards and visualisations
docs/               data dictionary, technical specs, data-pipeline guide
tests/              unit + scenario tests for every module
deploy/             Dockerfile support, compose, run guide
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build the sample database (synthetic panel for 3 Ontario pilot counties)
python -m src.ingestion.database_initializer --db data/farmrisk.db --overwrite
python -m src.ingestion.schema_migration --db data/farmrisk.db

# 3. Run the tests
PYTHONPATH=. pytest tests/

# 4. Start the API (docs at http://localhost:8000/docs)
export FARMRISK_ALLOW_INSECURE=1        # dev only; use FARMRISK_API_KEYS in prod
uvicorn src.api.main:app --reload
```

Then open `src/webui/index.html` in a browser (works standalone in Demo mode, or
point it at the running API in Live mode).

## Real-data pipeline

Four connectors replace the synthetic panel with real, provenance-tagged data.
Full instructions in [`docs/data_pipeline.md`](docs/data_pipeline.md).

| Source | Provider | Setup |
| --- | --- | --- |
| Weather (temp, precip, soil moisture) | Open-Meteo (ERA5) | none — no key |
| Yields | Statistics Canada / OMAFRA | vector IDs |
| Satellite crop health (NDVI) | Copernicus Sentinel Hub | free account + OAuth |
| Commodity prices | Statistics Canada | vector IDs |

```bash
# Example: real weather for the Huron pilot field
python -m src.ingestion.connectors.weather_openmeteo \
    --lat 43.70 --lon -81.55 --unit-id 1 \
    --start 2004-01-01 --end 2024-12-31 --db data/farmrisk.db
```

## Key methods

- **Digital twin** — growing-degree-day phenology with non-linear heat × moisture
  compounding during the flowering window (`src/engine/biological_engine.py`).
- **Extreme Value Theory** — Generalized Pareto tail fit for probable-maximum-loss
  return levels (numpy method-of-moments; SciPy MLE if available).
- **Copula** — Gumbel upper-tail dependence prices the failure of portfolio
  diversification in the tail.
- **Non-stationarity** — every baseline is forward-projected with a trend vector,
  never a flat historical mean.

## Documentation

- [`docs/data_dictionary.md`](docs/data_dictionary.md) — every table and column.
- [`docs/data_pipeline.md`](docs/data_pipeline.md) — real-data connectors + scheduling.
- [`deploy/README.md`](deploy/README.md) — containerized deployment.
- [`CHANGELOG.md`](CHANGELOG.md) — version history.

## Tech stack

Python · FastAPI · pandas / numpy · SQLite (→ Postgres/PostGIS for production) ·
reportlab · pytest.

## License

[MIT](LICENSE) © 2026 Alireza Kermani

## Disclaimer

This software is for research and demonstration. It does not constitute insurance,
financial, or actuarial advice, and its outputs must not be used to price real
policies without independent validation on real, verified data.
