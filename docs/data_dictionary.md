# FarmRisk.AI — Data Blueprint Dictionary

**Engine:** Parametric winter-wheat risk engine, Ontario
**Panel:** 2004–2024 (21 crop years) · **Pilot units:** Huron (`ON-HUR`), Chatham-Kent (`ON-CHK`), Perth (`ON-PER`)
**Builder:** `src/ingestion/database_initializer.py` → `data/farmrisk.db` (SQLite)

The schema is a star around `spatial_units` (the geographic root). Every other module joins back to it through `unit_id`. SQLite type affinities (`INTEGER`, `REAL`, `TEXT`) are shown alongside the logical type the engine treats each column as.

---

## 1. `spatial_units` — Geographic anchors & soil traits

The relational root. Static reference data; one row per insurable geographic unit. Soil traits feed the biological stress model (water-holding capacity gates drought damage) and define each unit's distinct risk fingerprint.

| Column | SQL Type | Logical | Architectural purpose |
|---|---|---|---|
| `unit_id` | INTEGER | PK | Surrogate primary key; the foreign-key target for every child table. |
| `unit_code` | TEXT | VARCHAR (unique) | Human-readable business key (e.g. `ON-HUR`); the stable join used in contracts and reports. |
| `county_name` | TEXT | VARCHAR | OMAFRA county label for reporting and aggregation. |
| `centroid_lat` | REAL | FLOAT | Latitude of the unit centroid; anchors ERA5-Land / ISIMIP grid-cell extraction. |
| `centroid_lon` | REAL | FLOAT | Longitude of the unit centroid; pairs with `centroid_lat` for spatial downscaling. |
| `elevation_m` | REAL | FLOAT | Mean elevation (m); lapse-rate correction on downscaled temperature. |
| `soil_texture_class` | TEXT | VARCHAR | USDA texture class (e.g. Clay Loam); modulates infiltration and drought response. |
| `soil_awc_mm` | REAL | FLOAT | Plant-available water capacity (mm) in the root zone; the buffer that delays moisture-deficit stress. |
| `soil_organic_carbon_pct` | REAL | FLOAT | Topsoil organic carbon (%); proxy for resilience and water retention. |
| `drainage_class` | TEXT | VARCHAR | Drainage regime; governs waterlogging and over-winter survival risk. |
| `arable_area_ha` | REAL | FLOAT | Total arable hectares; scales planted area and aggregate exposure. |
| `agro_ecozone` | TEXT | VARCHAR | Ecozone label for portfolio-level grouping and diversification analysis. |

---

## 2. `historical_yields` — Winter-wheat yield panel (2004–2024)

One row per `unit_id × crop_year × crop_type × data_source`. The observed loss record the engine calibrates against. Crucially, the technological yield trend is stored separately (`detrended_yield_t_ha`) so the climate-driven anomaly can be isolated — the core of the non-stationarity principle.

This table holds **two co-resident provenances** distinguished by `data_source`: synthetic rows (`MOCK`) seeded by `database_initializer.py`, and real rows (`OMAFRA`) loaded by `omafra_parser.py`. They coexist for the same county-year without collision because `data_source` is part of the natural key (see *Constraints*). **Downstream consumers must filter `WHERE data_source = 'OMAFRA'` to use real data only**; the engine should never mix sources in a single calibration.

| Column | SQL Type | Logical | Architectural purpose |
|---|---|---|---|
| `yield_id` | INTEGER | PK | Surrogate primary key. |
| `unit_id` | INTEGER | FK → `spatial_units.unit_id` | Geographic anchor for the observation. |
| `crop_year` | INTEGER | INTEGER | Harvest year (2004–2024); the temporal join key. |
| `crop_type` | TEXT | VARCHAR | Crop label (`winter_wheat`); future-proofs the panel for multi-crop expansion. |
| `planted_area_ha` | REAL | FLOAT | Hectares planted; the denominator before winterkill abandonment. Converted from raw OMAFRA acres (× 0.40468564). |
| `harvested_area_ha` | REAL | FLOAT | Hectares actually harvested; the gap to planted area captures abandonment loss. Converted from raw OMAFRA acres (× 0.40468564). |
| `yield_t_ha` | REAL | FLOAT | Realised yield (tonnes/ha); the headline observed outcome. Converted from raw OMAFRA bushels/acre (× 0.0672511, fixed winter-wheat factor — never auto-detected). |
| `production_t` | REAL | FLOAT | Total production (t), computed natively in metric = `yield_t_ha × harvested_area_ha`; ties yield to revenue exposure. |
| `detrended_yield_t_ha` | REAL | FLOAT | Yield with the technological trend removed; **isolates the climate signal** for calibration. |
| `yield_anomaly_pct` | REAL | FLOAT | % deviation from the non-stationary technological baseline; the standardized loss target. |
| `data_source` | TEXT | VARCHAR | **Provenance tag — part of the natural key.** `MOCK` (synthetic, from `database_initializer.py`) or `OMAFRA` (real, from `omafra_parser.py`). Defaults to `MOCK`. Filter on this to keep sources separate. |

*Constraints:* `UNIQUE(unit_id, crop_year, crop_type, data_source)` — `data_source` is included so synthetic (`MOCK`) and real (`OMAFRA`) rows for the same county-year-crop coexist without overwriting one another, while still preventing duplicates *within* a provenance.

### Provenance & unit-conversion contract

The `OMAFRA` loader (`omafra_parser.py`) enforces an explicit imperial→metric contract — raw input is **always** read as acres and bushels/acre and converted with fixed winter-wheat factors (no unit guessing):

| Raw OMAFRA field | Raw unit | Factor | Metric schema column |
|---|---|---|---|
| `seeded_acres` | acres | × 0.40468564 | `planted_area_ha` |
| `harvested_acres` | acres | × 0.40468564 | `harvested_area_ha` |
| `yield_per_acre` | bushels/acre | × 0.0672511 | `yield_t_ha` |
| *(derived)* | — | `yield_t_ha × harvested_area_ha` | `production_t` |

Write semantics are provenance-scoped: a real load **deletes only** rows matching `crop_year BETWEEN 2004 AND 2024 AND data_source = 'OMAFRA'` before appending (idempotent reloads), so `MOCK` rows are never cleared or overwritten. All writes run under `PRAGMA foreign_keys = ON` inside a single rollback-on-error transaction.

---

## Downstream Consumption Contract

**`historical_yields` is now multi-provenance.** Its composite natural key is:

```sql
UNIQUE (unit_id, crop_year, crop_type, data_source)
```

Including `data_source` in the key allows synthetic (`MOCK`) and real (`OMAFRA`) rows for the same `unit_id × crop_year × crop_type` to coexist in the table without collision or overwrite. As a direct consequence, **a raw `SELECT` from `historical_yields` returns roughly double the rows** (one `MOCK` + one `OMAFRA` per county-year) and will silently inflate or bias any analysis that does not filter by provenance.

> ⚠️ **Mandatory filter.** Every analytical, regression, calibration, and pricing module that reads the target variable (Y_it) **MUST** apply:
>
> ```sql
> WHERE data_source = 'OMAFRA'
> ```
>
> to isolate real historical yields from synthetic `MOCK` entries. Joining `historical_yields` to `climate_indices_historical` (or any other table) without this predicate will fan out across both provenances and corrupt the result. `MOCK` rows are retained only for pipeline testing and schema validation — they must never enter a model fit or a premium calculation.

Reference patterns:

```sql
-- Correct: real yields only
SELECT * FROM historical_yields WHERE data_source = 'OMAFRA';

-- Correct: join real yields to climate drivers
SELECT h.unit_id, h.crop_year, h.yield_t_ha, c.gdd_base0_c, c.heat_stress_days_gt30
FROM   historical_yields h
JOIN   climate_indices_historical c
       ON c.unit_id = h.unit_id AND c.crop_year = h.crop_year
WHERE  h.data_source = 'OMAFRA' AND c.data_source = 'ERA5-Land';
```

The same discipline applies per table to every `data_source` column in the schema (`OMAFRA` for yields, `ERA5-Land` for climate indices): always constrain provenance explicitly rather than relying on a table holding a single source.

---

## 3. `climate_indices_historical` — Aggregated ERA5-Land weather vectors

One row per `unit_id × crop_year`. Season-aggregated physical predictors that explain the observed yield anomalies. Built non-stationary: GDD trends up and soil moisture trends down across the panel, and hot/dry years co-occur so the compounding hazard is observable.

| Column | SQL Type | Logical | Architectural purpose |
|---|---|---|---|
| `index_id` | INTEGER | PK | Surrogate primary key. |
| `unit_id` | INTEGER | FK → `spatial_units.unit_id` | Geographic anchor. |
| `crop_year` | INTEGER | INTEGER | Crop year; joins to `historical_yields`. |
| `gdd_base0_c` | REAL | FLOAT | Season growing-degree days (base 0 °C); thermal-time driver of phenology. |
| `gdd_flowering_c` | REAL | FLOAT | GDD accumulated in the flowering window; the period of peak heat sensitivity. |
| `total_precip_mm` | REAL | FLOAT | Growing-season precipitation (mm); primary water-supply term. |
| `precip_anomaly_mm` | REAL | FLOAT | Deviation from the unit climatological norm; a standardized wetness/dryness signal. |
| `max_consecutive_dry_days` | INTEGER | INTEGER | Longest dry spell; captures drought *timing*, not just totals. |
| `frost_days` | INTEGER | INTEGER | Days below 0 °C; late-frost damage to early growth. |
| `heat_stress_days_gt30` | INTEGER | INTEGER | Days > 30 °C; **the parametric index basis** for flowering heat stress. |
| `mean_soil_moisture_vol` | REAL | FLOAT | Mean volumetric soil moisture; the moisture half of the compounding hazard. |
| `min_soil_moisture_vol` | REAL | FLOAT | Seasonal minimum soil moisture; marks acute drought stress. |
| `spei_3month` | REAL | FLOAT | Standardized Precipitation-Evapotranspiration Index; integrated drought severity. |
| `overwinter_min_temp_c` | REAL | FLOAT | Coldest over-winter temperature; **winterkill driver specific to winter wheat**. |
| `snow_cover_days` | INTEGER | INTEGER | Days of snow cover; insulating buffer that mitigates winterkill. |
| `data_source` | TEXT | VARCHAR | **Provenance tag — part of the natural key.** `MOCK` (synthetic baseline from `database_initializer.py`) or `ERA5-Land` (real vectors from `analytics/weather_extractor.py`). Defaults to `MOCK`. |

*Constraints:* `UNIQUE(unit_id, crop_year, data_source)` — `data_source` is included so synthetic (`MOCK`) and real (`ERA5-Land`) climate vectors for the same county-year coexist without overwriting one another. The weather extractor's refresh deletes **only** `data_source = 'ERA5-Land'` rows, leaving the `MOCK` baseline intact.

> ⚠️ **Source-matching rule for regressions.** When joining climate drivers to the yield target, both sides must be provenance-pinned: `historical_yields` on `data_source = 'OMAFRA'` **and** `climate_indices_historical` on `data_source = 'ERA5-Land'`. Mixing a `MOCK` source on either side of a regression or pricing calculation is a defect (see *Downstream Consumption Contract*).

---

## 4. `climate_isimip_parallel` — Factual vs. counterfactual hazard distributions

Matched-pair attribution rows per `unit_id × crop_year × gcm_model × scenario`. For each county-year and GCM the table stores a *factual* (observed-climate, `obsclim`) world and a *counterfactual* (`counterclim`) world with the warming signal removed. The ratio of exceedance probabilities quantifies how much hazard is attributable to climate change and feeds the pricing loading.

| Column | SQL Type | Logical | Architectural purpose |
|---|---|---|---|
| `scenario_id` | INTEGER | PK | Surrogate primary key. |
| `unit_id` | INTEGER | FK → `spatial_units.unit_id` | Geographic anchor. |
| `crop_year` | INTEGER | INTEGER | Reference year of the parallel-world draw. |
| `gcm_model` | TEXT | VARCHAR | Source global climate model (e.g. `GFDL-ESM4`); supports multi-model ensemble spread. |
| `isimip_scenario` | TEXT | VARCHAR | `factual` or `counterfactual`; the attribution axis. |
| `forcing_pathway` | TEXT | VARCHAR | ISIMIP forcing tag (`obsclim` / `counterclim`); documents the experiment. |
| `hazard_variable` | TEXT | VARCHAR | Hazard being characterised (`flowering_heat_stress_index`); keeps the table multi-hazard ready. |
| `hazard_value` | REAL | FLOAT | Drawn hazard intensity; the simulated magnitude of the peril. |
| `return_period_yr` | REAL | FLOAT | Implied return period (years) for the design threshold; communicates rarity. |
| `exceedance_prob` | REAL | FLOAT | P(hazard > design threshold); the annual probability that drives pure premium. |
| `warming_signal_c` | REAL | FLOAT | Attributable warming applied to this row (°C); the non-stationary forcing knob. |
| `attributable_risk_ratio` | REAL | FLOAT | P_factual / P_counterfactual; **fraction of risk attributable to climate change**, used as a pricing loading. |
| `gev_shape_k` | REAL | FLOAT | GEV shape parameter (ξ); governs tail heaviness of the hazard distribution. |
| `gev_scale_lambda` | REAL | FLOAT | GEV scale parameter; widens the distribution under warming. |

*Constraints:* `UNIQUE(unit_id, crop_year, gcm_model, isimip_scenario, hazard_variable)`.

---

## 5. `active_contracts` — Live parametric limits, triggers & payout math

In-force commercial policies (2026 coverage year, two per county). Encodes the full parametric structure: payout starts at `trigger_threshold`, ramps at `tick_value_cad` per index unit to `exit_threshold`, and caps at `max_payout_cad`. Premium is risk-loaded by the attributable-risk ratio so the non-stationary hazard is priced, not just modelled.

| Column | SQL Type | Logical | Architectural purpose |
|---|---|---|---|
| `contract_id` | INTEGER | PK | Surrogate primary key. |
| `unit_id` | INTEGER | FK → `spatial_units.unit_id` | Geographic anchor; ties the policy to its hazard and yield history. |
| `policyholder_ref` | TEXT | VARCHAR | External policy reference (e.g. `FR-ON-HUR-2026-01`). |
| `crop_type` | TEXT | VARCHAR | Insured crop (`winter_wheat`). |
| `coverage_year` | INTEGER | INTEGER | Year of cover; aligns with the seasonal index window. |
| `sum_insured_cad` | REAL | FLOAT | Total liability limit (CAD) = insured ha × expected revenue/ha. |
| `premium_cad` | REAL | FLOAT | Charged premium (CAD) = sum insured × rate. |
| `premium_rate_pct` | REAL | FLOAT | Rate on line (%); pure premium loaded by climate and expense factors. |
| `index_basis` | TEXT | VARCHAR | Index the payout reads from (`flowering_heat_stress_index`); links to `climate_indices_historical`. |
| `trigger_threshold` | REAL | FLOAT | Index level at which payout begins; the parametric strike. |
| `exit_threshold` | REAL | FLOAT | Index level of maximum payout; defines the linear payout ramp with the trigger. |
| `tick_value_cad` | REAL | FLOAT | CAD paid per index unit above the trigger = sum insured ÷ (exit − trigger). |
| `max_payout_cad` | REAL | FLOAT | Hard payout cap (= sum insured); bounds tail liability. |
| `deductible_cad` | REAL | FLOAT | Retained loss (CAD) before payout applies. |
| `basis_risk_score` | REAL | FLOAT | [0–1] residual mismatch between index payout and actual on-farm loss; the key product-quality KPI. |
| `contract_status` | TEXT | VARCHAR | Lifecycle state (`active`). |
| `inception_date` | TEXT | DATE (ISO-8601) | Cover start date. |
| `expiry_date` | TEXT | DATE (ISO-8601) | Cover end date. |

---

## Migration 002 — Geospatial, phenology & claims (`src/ingestion/schema_migration.py`)

The Phase-0 tables anchor everything on a county **centroid**. The B2B API prices at **asset level** and `POST /v1/risk-score` accepts a **GeoJSON polygon**, so migration 002 adds three tables (non-destructively and idempotently — existing rows are never touched, and a `schema_migrations` ledger records what has been applied). Apply with:

```bash
python -m src.ingestion.schema_migration --db data/farmrisk.db --seed
```

## 6. `asset_geometries` — Insured-asset field boundaries (GeoJSON polygons)

One row per insured asset. Stores the full GeoJSON polygon as TEXT plus its **derived** centroid, area and spatial basis-risk offset (all computed in pure Python — no geopandas/shapely dependency). Each asset hangs off a parent `spatial_units.unit_id` so the county climate panel is reused while basis risk is tracked at the finer asset scale. This is the table written by `register_asset()`, the server-side handler behind `POST /v1/risk-score`.

| Column | SQL Type | Logical | Architectural purpose |
|---|---|---|---|
| `asset_id` | INTEGER | PK | Surrogate primary key. |
| `asset_code` | TEXT | VARCHAR (unique) | Client-facing asset id; the upsert key on re-registration. |
| `unit_id` | INTEGER | FK → `spatial_units.unit_id` | Parent county whose climate/yield panel the asset is priced against. |
| `crop_id` | TEXT | VARCHAR | Crop grown on the asset; keys into `crop_phenology_stages`. |
| `planting_date` | TEXT | DATE (ISO-8601) | **Dynamic biofix** — the sowing date the digital twin starts GDD accrual from (never a fixed calendar assumption). |
| `geometry_geojson` | TEXT | JSON | Full GeoJSON `Polygon`/`MultiPolygon`; the authoritative field boundary. |
| `centroid_lat` | REAL | FLOAT | Derived area-weighted centroid latitude (shoelace on equirectangular projection). |
| `centroid_lon` | REAL | FLOAT | Derived centroid longitude. |
| `area_ha` | REAL | FLOAT | Derived polygon area in hectares; scales the sum insured and exposure. |
| `grid_offset_km` | REAL | FLOAT | Great-circle distance from asset centroid to the county centroid; **first-order spatial basis-risk signal** feeding both the resilience score and the premium loading. |
| `data_source` | TEXT | VARCHAR | Provenance (`API` for live registrations, `MOCK` for seeds). |

*Constraints:* `asset_code` UNIQUE; `FOREIGN KEY (unit_id) → spatial_units`.

## 7. `crop_phenology_stages` — Thermal-time (GDD) growth-stage lookup

The GDD definition of each crop's growth stages — the lookup the process-based digital twin reads to locate the flowering / grain-fill windows instead of hard-coding them. Seeded for `winter_wheat` (7 stages) and `grapevine` (4 stages).

| Column | SQL Type | Logical | Architectural purpose |
|---|---|---|---|
| `stage_id` | INTEGER | PK | Surrogate primary key. |
| `crop_id` | TEXT | VARCHAR | Crop the stage belongs to. |
| `stage_name` | TEXT | VARCHAR | Stage label (e.g. `flowering`, `grain_fill`). |
| `stage_order` | INTEGER | INTEGER | Ordinal position in the phenological sequence. |
| `gdd_base_c` | REAL | FLOAT | Base temperature for GDD accrual in this stage. |
| `gdd_upper_cap_c` | REAL | FLOAT | Upper developmental cap above which heat no longer advances development. |
| `gdd_start` | REAL | FLOAT | Accumulated GDD at stage onset. |
| `gdd_end` | REAL | FLOAT | Accumulated GDD at stage completion. |
| `is_critical` | INTEGER | BOOL (0/1) | 1 if the stage is yield-critical (heat/moisture sensitivity peaks here). |
| `gdd_trend_shift_per_year` | REAL | FLOAT | **Non-stationary hook** — lets flowering thermal targets drift with a warming season rather than freezing to a historical calendar date. |

*Constraints:* `UNIQUE(crop_id, stage_order)` and `UNIQUE(crop_id, stage_name)`.

## 8. `historical_claims` — Realised indemnity vs. modelled index (basis risk)

Realised claim history joined to the modelled index, carrying the per-record basis error **ε = |Y_actual − Y_index|**. This is the table the back-testing module (`src/pricing/backtest.py`) regresses over to calibrate the R² > 0.8 target and minimise basis risk.

| Column | SQL Type | Logical | Architectural purpose |
|---|---|---|---|
| `claim_id` | INTEGER | PK | Surrogate primary key. |
| `contract_id` | INTEGER | FK → `active_contracts.contract_id` (nullable) | Links to the policy; null for pre-contract backfill. |
| `unit_id` | INTEGER | FK → `spatial_units.unit_id` | Geographic anchor. |
| `asset_id` | INTEGER | FK → `asset_geometries.asset_id` (nullable) | Asset-level link; null for county-level claims. |
| `crop_year` | INTEGER | INTEGER | Claim year. |
| `crop_id` | TEXT | VARCHAR | Insured crop. |
| `actual_yield_t_ha` | REAL | FLOAT | **Y_actual** — the farm-level truth the index is validated against. |
| `index_yield_t_ha` | REAL | FLOAT | **Y_index** — the modelled index for the same asset-year. |
| `basis_error` | REAL | FLOAT | **ε = |Y_actual − Y_index|**; the headline basis-risk metric. |
| `indemnity_paid_cad` | REAL | FLOAT | Parametric payout actually made. |
| `actual_loss_cad` | REAL | FLOAT | Realised on-farm financial loss (for payout-vs-loss analysis). |
| `loss_ratio` | REAL | FLOAT | Indemnity ÷ premium, where known. |
| `data_source` | TEXT | VARCHAR | Provenance tag — part of the natural key. |

*Constraints:* `UNIQUE(unit_id, crop_year, crop_id, data_source)`; FKs to `spatial_units`, `active_contracts`, `asset_geometries`.

## 9. `audit_log` — Immutable, hash-chained decision record (`src/api/audit.py`)

The XAI / Transparency backbone and the store behind `GET /v1/audit-log/{id}`. **Append-only** (there is no update/delete path) and **tamper-evident**: each record hashes the previous record's hash together with a canonical serialisation of its own payload, so any retroactive edit breaks every subsequent hash and is caught by `verify_chain()`. Created idempotently — no separate migration needed.

| Column | SQL Type | Logical | Architectural purpose |
|---|---|---|---|
| `audit_id` | TEXT | UUID (PK) | Record id; **doubles as the `risk_score_id`/`quote_id`** returned to clients. |
| `seq` | INTEGER | INTEGER (unique) | Monotonic sequence position in the chain. |
| `created_utc` | TEXT | TIMESTAMP (ISO-8601) | Write time (UTC). |
| `endpoint` | TEXT | VARCHAR | Originating endpoint (`POST /v1/risk-score`, `POST /v1/quote`). |
| `subject_ref` | TEXT | VARCHAR | Business subject (e.g. `asset_code`) for lookup. |
| `request_json` | TEXT | JSON | Canonical request payload. |
| `response_json` | TEXT | JSON | Canonical response payload. |
| `logic_json` | TEXT | JSON | The **decision-logic / provenance block** (loss provenance, risk-factor components) — the explainable audit trail. |
| `prev_hash` | TEXT | SHA-256 | Hash of the previous record (genesis = 64 zeros). |
| `record_hash` | TEXT | SHA-256 | `sha256(prev_hash ‖ canonical(this record))`; the chain link. |

*Constraints:* `audit_id` PK; `seq` UNIQUE. No `UPDATE`/`DELETE` is issued by the application.

---

## Relational map

```
spatial_units (unit_id) ──┬──< historical_yields (unit_id, crop_year)
                          ├──< climate_indices_historical (unit_id, crop_year)
                          ├──< climate_isimip_parallel (unit_id, crop_year)
                          ├──< active_contracts (unit_id) ──< historical_claims (contract_id)
                          ├──< asset_geometries (unit_id) ──< historical_claims (asset_id)
                          └──< historical_claims (unit_id, crop_year)

crop_phenology_stages (crop_id)        # lookup keyed by crop_id (asset_geometries.crop_id)
audit_log (audit_id, seq)              # append-only hash chain; standalone system-of-record
```

The API layer (`src/api/`) exposes three endpoints over these tables: `POST /v1/risk-score` registers an `asset_geometries` row and runs the non-stationary loss model (`src/pricing/loss_model.py`) → Resilience Score + Probabilistic Loss; `POST /v1/quote` prices it (`src/pricing/pricing_engine.py`, `Gross = ExpectedLoss × RiskFactor + Expenses + Margin`, with a Gumbel-copula portfolio tail-dependence loading) → Gross Premium; every call writes an immutable `audit_log` record whose id is returned for `GET /v1/audit-log/{id}`.

`historical_yields` and `climate_indices_historical` join on `(unit_id, crop_year)` to regress observed losses on physical drivers — **scope the yield side to `data_source = 'OMAFRA'`** so the join doesn't fan out across the co-resident `MOCK` rows. `climate_isimip_parallel` supplies forward-looking, non-stationary hazard probabilities; `active_contracts.index_basis` reads the same index the climate table aggregates, closing the loop from physical hazard → parametric trigger → payout.

## Build & inspect

```bash
# 1. Build the database with synthetic (MOCK) rows
python -m src.ingestion.database_initializer --db data/farmrisk.db --overwrite --verbose

# 2. Load the real OMAFRA panel (coexists with MOCK; replaces only prior OMAFRA)
python -m src.ingestion.omafra_parser --csv data/omafra_winter_wheat_2004_2024.csv --db data/farmrisk.db
```

| Table | Rows after mock build | After OMAFRA load |
|---|---|---|
| `spatial_units` | 3 | 3 |
| `historical_yields` | 63 (`MOCK`) | 126 (63 `MOCK` + 63 `OMAFRA`) |
| `climate_indices_historical` | 63 | 63 |
| `climate_isimip_parallel` | 252 | 252 |
| `active_contracts` | 6 | 6 |
