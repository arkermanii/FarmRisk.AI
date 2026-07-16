# Changelog

All notable changes to FarmRisk.AI are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project uses
[Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`).

## [Unreleased]

### Added
- Web UI: draw a field boundary by hand on an interactive map (Leaflet + OSM);
  area is computed automatically from the drawn polygon.

- Ideas for the next version go here as you build them.

## [0.1.0] — 2026-07-16

First tagged version: a complete, tested prototype on synthetic/sample data.

### Added

**Data & schema**
- SQLite schema for spatial units, yields, climate indices, ISIMIP attribution,
  and contracts, with a deterministic synthetic-data initializer.
- Migration adding GeoJSON asset geometries, crop phenology stages, and a
  historical-claims table (with basis error `ε = |Y_actual − Y_index|`).
- OMAFRA winter-wheat yield loader (real public data) and a data dictionary.

**Engine**
- Biophysical digital twin: GDD phenology + non-linear heat × moisture
  compounding stress.
- Pluggable APSIM/DSSAT crop-model wrapper with a working fallback backend.
- Seasonal → daily weather downscaler feeding the twin.

**Pricing & risk**
- Non-stationary Monte-Carlo probabilistic loss model with an EVT (GPD) tail and
  a 0–100 resilience score.
- Actuarial pricing engine (`Gross = ExpectedLoss × RiskFactor + Expenses +
  Margin`) with a Gumbel-copula portfolio tail-dependence loading.
- Multi-factor index calibration (incl. digital-twin and satellite NDVI
  predictors) and a basis-risk back-testing harness targeting `R² > 0.8`.

**API & UI**
- FastAPI microservice: `POST /v1/risk-score`, `POST /v1/quote`,
  `GET /v1/audit-log/{id}`, with API-key auth, request-id middleware, a canonical
  error envelope, and enriched OpenAPI docs.
- Immutable, hash-chained audit log and a client-facing PDF Transparency Report.
- Single-file browser UI with in-browser Demo mode and Live API mode.

**Real-data pipeline**
- Connectors for weather (Open-Meteo/ERA5), yields (StatCan WDS), satellite crop
  health (Copernicus Sentinel Hub NDVI), and commodity prices (StatCan) — each
  cleans, validates, and writes provenance-tagged rows idempotently.
- Real market price wired into the loss model (falls back to a constant safely).

**Quality**
- Unit and scenario tests across every module (engine, pricing, calibration,
  connectors, API, audit chain).

**Ops**
- Containerized deployment (Dockerfile, compose, entrypoint) and a deployment
  guide.

### Notes
- The bundled database is synthetic/sample data; the engine is a demonstration of
  the architecture, not a production pricing system.

[Unreleased]: https://github.com/USERNAME/FarmRisk.AI/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/USERNAME/FarmRisk.AI/releases/tag/v0.1.0
