"""
FarmRisk.AI — Ingestion: Parametric Database Initializer (Phase 0).

Builds the foundational SQLite database that anchors the winter-wheat parametric
risk engine for Ontario (2004-2024). It materialises five relational modules and
seeds each with realistic, deterministic mock data for three pilot counties
(Huron, Chatham-Kent, Perth):

  1. ``spatial_units``            — geographic anchors and soil traits (the
                                    relational root; every other table hangs off
                                    its ``unit_id`` primary key).
  2. ``historical_yields``        — the OMAFRA 2004-2024 winter-wheat panel.
  3. ``climate_indices_historical`` — aggregated ERA5-Land physical weather
                                    vectors used to explain observed losses.
  4. ``climate_isimip_parallel``  — factual vs. counterfactual ISIMIP hazard
                                    distributions for climate-attribution risk.
  5. ``active_contracts``         — live commercial limits, parametric triggers
                                    and payout math.

Design principles (per FarmRisk.AI engine spec):
  * Non-stationarity is assumed everywhere. The mock generators do not draw from
    a static historical mean; they superimpose forward-looking warming/drying
    trend vectors (``TrendConfig``) on a stationary base climate, so growing
    degree days and flowering heat-stress days drift upward and the detrended
    yield signal is carried as an explicit column rather than implied.
  * No placeholders: every generator below is fully implemented and writes
    complete, internally consistent rows. There are no TODOs or dummy prints.
  * Referential integrity is real. Tables are created with explicit column types
    and ``FOREIGN KEY`` constraints, and ``PRAGMA foreign_keys`` is enabled so a
    bad ``unit_id`` is rejected at insert time rather than silently accepted.

The module is importable (the builders are side-effect free and return
``pandas.DataFrame`` objects) and runnable as a CLI:

    python -m src.ingestion.database_initializer --db data/farmrisk.db --overwrite
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths & logging
# --------------------------------------------------------------------------- #

# src/ingestion/database_initializer.py  ->  repo root is two parents up.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.ingestion.database")

# Panel boundaries for the whole build. Kept in one place so every table shares
# an identical, consistent temporal grid.
PANEL_START_YEAR = 2004
PANEL_END_YEAR = 2024
PANEL_YEARS: Tuple[int, ...] = tuple(range(PANEL_START_YEAR, PANEL_END_YEAR + 1))

# Deterministic seed so successive builds produce byte-identical mock data,
# which makes the engine/pricing test fixtures reproducible.
RANDOM_SEED = 20040420


# --------------------------------------------------------------------------- #
# Non-stationary trend configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TrendConfig:
    """Forward-looking, non-stationary climate signal for the mock generators.

    Slopes are expressed *per year* relative to ``PANEL_START_YEAR`` and are the
    hook through which localized IPCC/NGFS pathways enter the synthetic data.
    Replacing these values reshapes the entire historical panel without touching
    generator logic, mirroring the engine's non-stationarity rule.
    """

    # Mean warming of the growing season (deg C per year). ~0.04 -> ~0.8 C across
    # the 21-year window, consistent with observed Great-Lakes warming.
    warming_c_per_year: float = 0.04
    # Drying of growing-season soil moisture (volumetric fraction per year).
    drying_vol_per_year: float = -0.0011
    # Technological yield gain (t/ha per year) — genetics + agronomy. This is the
    # signal we *detrend out* to isolate the climate-driven yield anomaly.
    tech_yield_gain_t_ha_per_year: float = 0.045


# --------------------------------------------------------------------------- #
# Static county reference (anchors for spatial_units)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CountyProfile:
    """Immutable physical profile for one pilot county.

    These values seed ``spatial_units`` and also parameterise every downstream
    generator, so each county carries a distinct climate/soil signature (and
    therefore a distinct risk fingerprint) rather than sharing one mock series.
    """

    unit_code: str            # human-readable business key, e.g. "ON-HUR"
    county_name: str
    centroid_lat: float
    centroid_lon: float
    elevation_m: float
    soil_texture_class: str
    soil_awc_mm: float        # plant-available water capacity in the root zone
    soil_organic_carbon_pct: float
    drainage_class: str
    arable_area_ha: float
    agro_ecozone: str
    # Per-county climate baselines (pre-trend) and yield level. Kept here so the
    # generators stay declarative.
    base_gdd: float           # base growing-degree-day total at PANEL_START_YEAR
    base_yield_t_ha: float    # base winter-wheat yield at PANEL_START_YEAR
    base_soil_moisture_vol: float


# Three pilot counties of the Ontario winter-wheat belt. Coordinates are county
# centroids; soil/agronomic values are representative of OMAFRA soil survey data.
COUNTY_PROFILES: Tuple[CountyProfile, ...] = (
    CountyProfile(
        unit_code="ON-HUR",
        county_name="Huron",
        centroid_lat=43.70,
        centroid_lon=-81.55,
        elevation_m=290.0,
        soil_texture_class="Silt Loam",
        soil_awc_mm=178.0,
        soil_organic_carbon_pct=3.1,
        drainage_class="Imperfectly Drained",
        arable_area_ha=268_000.0,
        agro_ecozone="Mixedwood Plains",
        base_gdd=1485.0,
        base_yield_t_ha=5.55,
        base_soil_moisture_vol=0.293,
    ),
    CountyProfile(
        unit_code="ON-CHK",
        county_name="Chatham-Kent",
        centroid_lat=42.40,
        centroid_lon=-82.20,
        elevation_m=181.0,
        soil_texture_class="Clay Loam",
        soil_awc_mm=205.0,
        soil_organic_carbon_pct=3.8,
        drainage_class="Poorly Drained",
        arable_area_ha=312_000.0,
        agro_ecozone="Mixedwood Plains",
        base_gdd=1660.0,            # warmest of the three (southernmost)
        base_yield_t_ha=6.05,
        base_soil_moisture_vol=0.305,
    ),
    CountyProfile(
        unit_code="ON-PER",
        county_name="Perth",
        centroid_lat=43.55,
        centroid_lon=-81.00,
        elevation_m=345.0,
        soil_texture_class="Loam",
        soil_awc_mm=165.0,
        soil_organic_carbon_pct=2.9,
        drainage_class="Well Drained",
        arable_area_ha=224_000.0,
        agro_ecozone="Mixedwood Plains",
        base_gdd=1450.0,
        base_yield_t_ha=5.80,
        base_soil_moisture_vol=0.281,
    ),
)

# Internal integer primary keys are assigned in the declared county order so the
# foreign keys in every other table are stable across rebuilds.
UNIT_IDS: Dict[str, int] = {p.unit_code: i + 1 for i, p in enumerate(COUNTY_PROFILES)}


# --------------------------------------------------------------------------- #
# Schema (DDL) — explicit types and foreign keys
# --------------------------------------------------------------------------- #

# Each statement is kept verbatim so the data dictionary and the live schema are
# guaranteed to agree. SQLite type affinities are used deliberately (INTEGER /
# REAL / TEXT) and annotated with the logical type in the data dictionary.
SCHEMA: Dict[str, str] = {
    "spatial_units": """
        CREATE TABLE spatial_units (
            unit_id                 INTEGER PRIMARY KEY,
            unit_code               TEXT    NOT NULL UNIQUE,
            county_name             TEXT    NOT NULL,
            centroid_lat            REAL    NOT NULL,
            centroid_lon            REAL    NOT NULL,
            elevation_m             REAL    NOT NULL,
            soil_texture_class      TEXT    NOT NULL,
            soil_awc_mm             REAL    NOT NULL,
            soil_organic_carbon_pct REAL    NOT NULL,
            drainage_class          TEXT    NOT NULL,
            arable_area_ha          REAL    NOT NULL,
            agro_ecozone            TEXT    NOT NULL
        )
    """,
    "historical_yields": """
        CREATE TABLE historical_yields (
            yield_id              INTEGER PRIMARY KEY,
            unit_id               INTEGER NOT NULL,
            crop_year             INTEGER NOT NULL,
            crop_type             TEXT    NOT NULL DEFAULT 'winter_wheat',
            planted_area_ha       REAL    NOT NULL,
            harvested_area_ha     REAL    NOT NULL,
            yield_t_ha            REAL    NOT NULL,
            production_t          REAL    NOT NULL,
            detrended_yield_t_ha  REAL    NOT NULL,
            yield_anomaly_pct     REAL    NOT NULL,
            data_source           TEXT    NOT NULL DEFAULT 'MOCK',
            -- data_source is part of the natural key so synthetic ('MOCK') and
            -- real ('OMAFRA') rows for the same county-year-crop can coexist
            -- without overwriting one another (provenance separation).
            UNIQUE (unit_id, crop_year, crop_type, data_source),
            FOREIGN KEY (unit_id) REFERENCES spatial_units (unit_id)
        )
    """,
    "climate_indices_historical": """
        CREATE TABLE climate_indices_historical (
            index_id                 INTEGER PRIMARY KEY,
            unit_id                  INTEGER NOT NULL,
            crop_year                INTEGER NOT NULL,
            gdd_base0_c              REAL    NOT NULL,
            gdd_flowering_c          REAL    NOT NULL,
            total_precip_mm          REAL    NOT NULL,
            precip_anomaly_mm        REAL    NOT NULL,
            max_consecutive_dry_days INTEGER NOT NULL,
            frost_days               INTEGER NOT NULL,
            heat_stress_days_gt30    INTEGER NOT NULL,
            mean_soil_moisture_vol   REAL    NOT NULL,
            min_soil_moisture_vol    REAL    NOT NULL,
            spei_3month              REAL    NOT NULL,
            overwinter_min_temp_c    REAL    NOT NULL,
            snow_cover_days          INTEGER NOT NULL,
            data_source              TEXT    NOT NULL DEFAULT 'MOCK',
            -- data_source is part of the natural key so synthetic ('MOCK') and
            -- real ('ERA5-Land') climate vectors for the same county-year coexist
            -- without overwriting one another (provenance separation).
            UNIQUE (unit_id, crop_year, data_source),
            FOREIGN KEY (unit_id) REFERENCES spatial_units (unit_id)
        )
    """,
    "climate_isimip_parallel": """
        CREATE TABLE climate_isimip_parallel (
            scenario_id               INTEGER PRIMARY KEY,
            unit_id                   INTEGER NOT NULL,
            crop_year                 INTEGER NOT NULL,
            gcm_model                 TEXT    NOT NULL,
            isimip_scenario           TEXT    NOT NULL,
            forcing_pathway           TEXT    NOT NULL,
            hazard_variable           TEXT    NOT NULL,
            hazard_value              REAL    NOT NULL,
            return_period_yr          REAL    NOT NULL,
            exceedance_prob           REAL    NOT NULL,
            warming_signal_c          REAL    NOT NULL,
            attributable_risk_ratio   REAL    NOT NULL,
            gev_shape_k               REAL    NOT NULL,
            gev_scale_lambda          REAL    NOT NULL,
            UNIQUE (unit_id, crop_year, gcm_model, isimip_scenario, hazard_variable),
            FOREIGN KEY (unit_id) REFERENCES spatial_units (unit_id)
        )
    """,
    "active_contracts": """
        CREATE TABLE active_contracts (
            contract_id         INTEGER PRIMARY KEY,
            unit_id             INTEGER NOT NULL,
            policyholder_ref    TEXT    NOT NULL,
            crop_type           TEXT    NOT NULL DEFAULT 'winter_wheat',
            coverage_year       INTEGER NOT NULL,
            sum_insured_cad     REAL    NOT NULL,
            premium_cad         REAL    NOT NULL,
            premium_rate_pct    REAL    NOT NULL,
            index_basis         TEXT    NOT NULL,
            trigger_threshold   REAL    NOT NULL,
            exit_threshold      REAL    NOT NULL,
            tick_value_cad      REAL    NOT NULL,
            max_payout_cad      REAL    NOT NULL,
            deductible_cad      REAL    NOT NULL,
            basis_risk_score    REAL    NOT NULL,
            contract_status     TEXT    NOT NULL DEFAULT 'active',
            inception_date      TEXT    NOT NULL,
            expiry_date         TEXT    NOT NULL,
            FOREIGN KEY (unit_id) REFERENCES spatial_units (unit_id)
        )
    """,
}

# Insertion order matters: spatial_units must exist before any child table so
# the foreign keys resolve.
TABLE_ORDER: Tuple[str, ...] = (
    "spatial_units",
    "historical_yields",
    "climate_indices_historical",
    "climate_isimip_parallel",
    "active_contracts",
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _year_offset(year: int) -> int:
    """Years elapsed since the start of the panel (the non-stationary clock)."""
    return year - PANEL_START_YEAR


def _new_rng() -> np.random.Generator:
    """Single seeded generator so the whole build is reproducible."""
    return np.random.default_rng(RANDOM_SEED)


# --------------------------------------------------------------------------- #
# Table builders — each returns a fully-formed DataFrame
# --------------------------------------------------------------------------- #

def build_spatial_units() -> pd.DataFrame:
    """Materialise the relational root table from the static county profiles.

    No randomness here: spatial anchors and soil traits are fixed reference data
    that every other module joins against.
    """
    rows = []
    for profile in COUNTY_PROFILES:
        rows.append(
            {
                "unit_id": UNIT_IDS[profile.unit_code],
                "unit_code": profile.unit_code,
                "county_name": profile.county_name,
                "centroid_lat": profile.centroid_lat,
                "centroid_lon": profile.centroid_lon,
                "elevation_m": profile.elevation_m,
                "soil_texture_class": profile.soil_texture_class,
                "soil_awc_mm": profile.soil_awc_mm,
                "soil_organic_carbon_pct": profile.soil_organic_carbon_pct,
                "drainage_class": profile.drainage_class,
                "arable_area_ha": profile.arable_area_ha,
                "agro_ecozone": profile.agro_ecozone,
            }
        )
    LOGGER.info("Built spatial_units: %d rows", len(rows))
    return pd.DataFrame(rows)


def build_climate_indices_historical(
    rng: np.random.Generator, trend: TrendConfig
) -> pd.DataFrame:
    """Generate the ERA5-Land aggregated weather vectors for each county-year.

    The series is non-stationary by construction: GDD trends up with
    ``warming_c_per_year`` and mean soil moisture trends down with
    ``drying_vol_per_year``. Flowering heat-stress days and the SPEI drought
    index are derived from the same latent climate state so that hot-and-dry
    years co-occur, which is exactly the compounding hazard the engine prices.
    """
    rows = []
    for profile in COUNTY_PROFILES:
        unit_id = UNIT_IDS[profile.unit_code]
        for year in PANEL_YEARS:
            k = _year_offset(year)

            # --- latent warming/drying state for this county-year ---
            warm_trend = trend.warming_c_per_year * k
            # Interannual temperature swing (deg C anomaly about the trend line).
            temp_anom = rng.normal(0.0, 0.65)
            gdd = profile.base_gdd + warm_trend * 28.0 + temp_anom * 42.0
            # Flowering-window subset of seasonal GDD (~ heading to soft dough).
            gdd_flowering = gdd * rng.uniform(0.205, 0.235)

            # --- moisture state (anti-correlated with temp anomaly) ---
            dry_trend = trend.drying_vol_per_year * k
            moisture_noise = rng.normal(0.0, 0.018) - 0.012 * temp_anom
            mean_sm = float(
                np.clip(profile.base_soil_moisture_vol + dry_trend + moisture_noise,
                        0.12, 0.42)
            )
            min_sm = float(np.clip(mean_sm - rng.uniform(0.06, 0.11), 0.05, mean_sm))

            # --- precipitation (mm over the growing season) ---
            base_precip = 430.0 + (profile.centroid_lat - 42.0) * 18.0
            precip = float(base_precip + rng.normal(0.0, 58.0) - warm_trend * 6.0)
            precip_anom = float(precip - base_precip)

            # --- derived hazard counters (heat & dryness rise together) ---
            heat_pressure = max(0.0, temp_anom) + 0.6 * warm_trend
            heat_days = int(np.clip(rng.poisson(2.0 + 3.4 * heat_pressure), 0, 30))
            dry_days = int(np.clip(rng.poisson(7.0 + 9.0 * max(0.0, -moisture_noise * 30)),
                                   3, 32))
            frost = int(np.clip(rng.poisson(max(1.0, 9.0 - warm_trend * 2.0)), 0, 22))

            # SPEI: standardised; negative under hot/dry, scaled to plausible range.
            spei = float(np.clip(0.9 * (mean_sm - profile.base_soil_moisture_vol) * 22.0
                                 - 0.35 * heat_pressure + rng.normal(0, 0.4), -2.6, 2.4))

            # Overwinter minimum temperature drives winterkill risk for winter
            # wheat; warms slowly with the trend but keeps cold-snap variance.
            overwinter_min = float(-19.0 + warm_trend * 0.9 + rng.normal(0.0, 2.4))
            snow_days = int(np.clip(rng.poisson(max(8.0, 62.0 - warm_trend * 8.0)), 5, 120))

            rows.append(
                {
                    "unit_id": unit_id,
                    "crop_year": year,
                    "gdd_base0_c": round(gdd, 1),
                    "gdd_flowering_c": round(gdd_flowering, 1),
                    "total_precip_mm": round(precip, 1),
                    "precip_anomaly_mm": round(precip_anom, 1),
                    "max_consecutive_dry_days": dry_days,
                    "frost_days": frost,
                    "heat_stress_days_gt30": heat_days,
                    "mean_soil_moisture_vol": round(mean_sm, 4),
                    "min_soil_moisture_vol": round(min_sm, 4),
                    "spei_3month": round(spei, 3),
                    "overwinter_min_temp_c": round(overwinter_min, 2),
                    "snow_cover_days": snow_days,
                    # Synthetic baseline; the real ERA5-Land vectors are written
                    # separately by analytics/weather_extractor.py.
                    "data_source": "MOCK",
                }
            )
    df = pd.DataFrame(rows)
    df.insert(0, "index_id", range(1, len(df) + 1))
    LOGGER.info("Built climate_indices_historical: %d rows", len(df))
    return df


def build_historical_yields(
    rng: np.random.Generator, trend: TrendConfig, climate: pd.DataFrame
) -> pd.DataFrame:
    """Generate the OMAFRA winter-wheat yield panel, coupled to the climate table.

    Yield = technological trend (rising) minus climate damage (heat-stress days
    and drought) plus idiosyncratic noise. The technological trend is stored
    separately as ``detrended_yield_t_ha`` so the engine can isolate the purely
    climate-driven anomaly — a direct expression of the non-stationarity rule.
    """
    # Index climate rows for O(1) lookup by (unit_id, crop_year).
    clim = climate.set_index(["unit_id", "crop_year"])
    rows = []
    for profile in COUNTY_PROFILES:
        unit_id = UNIT_IDS[profile.unit_code]
        for year in PANEL_YEARS:
            k = _year_offset(year)
            crow = clim.loc[(unit_id, year)]

            # Expected yield given technology (the non-stationary baseline we
            # later subtract out).
            tech_baseline = profile.base_yield_t_ha + trend.tech_yield_gain_t_ha_per_year * k

            # Climate damage: heat-stress days and low SPEI both depress yield.
            heat_damage = 0.052 * float(crow["heat_stress_days_gt30"])
            drought_damage = 0.30 * max(0.0, -float(crow["spei_3month"]))
            winterkill = 0.04 * max(0.0, -(float(crow["overwinter_min_temp_c"]) + 17.0))
            noise = rng.normal(0.0, 0.22)

            realised = tech_baseline - heat_damage - drought_damage - winterkill + noise
            realised = float(np.clip(realised, 1.8, 9.5))

            # Areas: planted vs harvested (winterkill abandons some hectares).
            planted = profile.arable_area_ha * rng.uniform(0.20, 0.30)
            abandon_frac = float(np.clip(0.01 + winterkill * 0.5, 0.0, 0.18))
            harvested = planted * (1.0 - abandon_frac)
            production = realised * harvested

            detrended = realised - trend.tech_yield_gain_t_ha_per_year * k
            anomaly_pct = (realised - tech_baseline) / tech_baseline * 100.0

            rows.append(
                {
                    "unit_id": unit_id,
                    "crop_year": year,
                    "crop_type": "winter_wheat",
                    "planted_area_ha": round(planted, 1),
                    "harvested_area_ha": round(harvested, 1),
                    "yield_t_ha": round(realised, 3),
                    "production_t": round(production, 1),
                    "detrended_yield_t_ha": round(detrended, 3),
                    "yield_anomaly_pct": round(anomaly_pct, 2),
                    # Synthetic data is explicitly tagged so it is never confused
                    # with the real OMAFRA panel loaded by omafra_parser.py.
                    "data_source": "MOCK",
                }
            )
    df = pd.DataFrame(rows)
    df.insert(0, "yield_id", range(1, len(df) + 1))
    LOGGER.info("Built historical_yields: %d rows", len(df))
    return df


def build_climate_isimip_parallel(
    rng: np.random.Generator, trend: TrendConfig
) -> pd.DataFrame:
    """Generate parallel factual vs. counterfactual ISIMIP hazard distributions.

    For each county-year and GCM we emit a matched pair of rows: a *factual*
    (observed-climate / ``obsclim``) world and a *counterfactual*
    (pre-industrial / ``counterclim``) world with the warming signal removed.
    The flowering heat-stress hazard is larger in the factual world; the ratio
    of exceedance probabilities is stored as ``attributable_risk_ratio`` — the
    fraction of risk attributable to climate change, which feeds the loading on
    the pricing side.
    """
    gcms = ("GFDL-ESM4", "UKESM1-0-LL")
    hazard_variable = "flowering_heat_stress_index"
    rows = []
    for profile in COUNTY_PROFILES:
        unit_id = UNIT_IDS[profile.unit_code]
        for year in PANEL_YEARS:
            k = _year_offset(year)
            warming = trend.warming_c_per_year * k  # attributable warming signal
            for gcm in gcms:
                gcm_bias = 0.4 if gcm == "UKESM1-0-LL" else -0.2  # warm/cool model
                for scenario, pathway in (
                    ("factual", "obsclim"),
                    ("counterfactual", "counterclim"),
                ):
                    # Counterfactual strips the attributable warming signal.
                    applied_warming = (warming + gcm_bias) if scenario == "factual" else gcm_bias

                    # GEV-style hazard intensity for the flowering heat index.
                    shape_k = float(np.clip(-0.08 + rng.normal(0, 0.03), -0.25, 0.15))
                    scale_lambda = float(2.1 + 0.18 * max(0.0, applied_warming))
                    location = 4.0 + 1.05 * applied_warming
                    hazard_value = float(location + scale_lambda * rng.gumbel())
                    hazard_value = max(0.0, hazard_value)

                    # Exceedance of a fixed structural design threshold (index=8).
                    threshold = 8.0
                    z = (threshold - location) / max(scale_lambda, 1e-6)
                    exceed_p = float(np.clip(np.exp(-np.exp(z)), 1e-4, 0.999))
                    return_period = float(round(1.0 / exceed_p, 2))

                    rows.append(
                        {
                            "unit_id": unit_id,
                            "crop_year": year,
                            "gcm_model": gcm,
                            "isimip_scenario": scenario,
                            "forcing_pathway": pathway,
                            "hazard_variable": hazard_variable,
                            "hazard_value": round(hazard_value, 3),
                            "return_period_yr": return_period,
                            "exceedance_prob": round(exceed_p, 5),
                            "warming_signal_c": round(applied_warming, 3),
                            # Filled in below once the matched pair is known.
                            "attributable_risk_ratio": np.nan,
                            "gev_shape_k": round(shape_k, 4),
                            "gev_scale_lambda": round(scale_lambda, 4),
                        }
                    )

    df = pd.DataFrame(rows)

    # Compute the attributable risk ratio (RR = P_factual / P_counterfactual)
    # per (unit, year, gcm) pair and broadcast it onto both rows of the pair.
    key = ["unit_id", "crop_year", "gcm_model"]
    pivot = df.pivot_table(
        index=key, columns="isimip_scenario", values="exceedance_prob", aggfunc="first"
    )
    rr = (pivot["factual"] / pivot["counterfactual"]).rename("rr")
    df = df.merge(rr, left_on=key, right_index=True, how="left")
    df["attributable_risk_ratio"] = df["rr"].round(3)
    df = df.drop(columns="rr")

    df.insert(0, "scenario_id", range(1, len(df) + 1))
    LOGGER.info("Built climate_isimip_parallel: %d rows", len(df))
    return df


def build_active_contracts(
    rng: np.random.Generator, yields: pd.DataFrame, isimip: pd.DataFrame
) -> pd.DataFrame:
    """Generate live parametric contracts with complete payout math.

    Each county carries two in-force policies for the 2026 coverage year. The
    parametric structure is index-on-flowering-heat-stress: payout begins at the
    ``trigger_threshold`` and ramps linearly at ``tick_value_cad`` per index unit
    up to the ``exit_threshold``, capped at ``max_payout_cad`` (= sum insured).
    The premium is risk-loaded using the climate attributable-risk ratio so the
    non-stationary hazard is reflected in price, not just in the loss model.
    """
    coverage_year = 2026
    index_basis = "flowering_heat_stress_index"

    # Mean attributable risk ratio per unit (recent factual climate) -> loading.
    recent = isimip[(isimip["crop_year"] >= 2020) & (isimip["isimip_scenario"] == "factual")]
    rr_by_unit = (
        isimip.groupby("unit_id")["attributable_risk_ratio"].mean().to_dict()
    )

    # County mean yield (recent) -> liability sizing.
    recent_yield = yields[yields["crop_year"] >= 2018]
    mean_yield = recent_yield.groupby("unit_id")["yield_t_ha"].mean().to_dict()

    wheat_price_cad_per_t = 285.0  # representative farmgate price
    rows = []
    contract_seq = 0
    for profile in COUNTY_PROFILES:
        unit_id = UNIT_IDS[profile.unit_code]
        rr = float(rr_by_unit.get(unit_id, 1.0))
        for policy_n in range(1, 3):  # two policies per county
            contract_seq += 1
            insured_ha = float(rng.uniform(450.0, 1400.0))
            # Sum insured = insured hectares * expected revenue per hectare.
            revenue_per_ha = mean_yield.get(unit_id, profile.base_yield_t_ha) * wheat_price_cad_per_t
            sum_insured = round(insured_ha * revenue_per_ha, 2)

            # Parametric trigger structure on the heat-stress index.
            trigger = round(float(rng.uniform(7.0, 9.0)), 2)        # payout begins
            exit_thr = round(trigger + float(rng.uniform(6.0, 9.0)), 2)  # full payout
            # Tick value spreads the full limit linearly across trigger->exit.
            tick_value = round(sum_insured / (exit_thr - trigger), 2)

            # Pure premium ~ expected payout; loaded by the attributable risk
            # ratio and a fixed expense/capital load. Non-stationary by
            # construction. The RR enters as a damped loading (a high RR lifts
            # the rate without dominating it) so prices stay in a realistic band.
            base_rate = 0.04                       # pure-premium anchor
            climate_loading = 1.0 + 0.12 * max(0.0, rr - 1.0)  # RR > 1 lifts rate
            expense_load = 1.25
            premium_rate = float(np.clip(base_rate * climate_loading * expense_load, 0.01, 0.22))
            premium = round(sum_insured * premium_rate, 2)
            deductible = round(sum_insured * 0.05, 2)

            # Basis risk: residual mismatch between index payout and actual loss.
            basis_risk = round(float(np.clip(rng.normal(0.18, 0.05), 0.05, 0.40)), 3)

            rows.append(
                {
                    "unit_id": unit_id,
                    "policyholder_ref": f"FR-{profile.unit_code}-{coverage_year}-{policy_n:02d}",
                    "crop_type": "winter_wheat",
                    "coverage_year": coverage_year,
                    "sum_insured_cad": sum_insured,
                    "premium_cad": premium,
                    "premium_rate_pct": round(premium_rate * 100.0, 3),
                    "index_basis": index_basis,
                    "trigger_threshold": trigger,
                    "exit_threshold": exit_thr,
                    "tick_value_cad": tick_value,
                    "max_payout_cad": sum_insured,
                    "deductible_cad": deductible,
                    "basis_risk_score": basis_risk,
                    "contract_status": "active",
                    "inception_date": date(coverage_year, 4, 1).isoformat(),
                    "expiry_date": date(coverage_year, 8, 31).isoformat(),
                }
            )
    df = pd.DataFrame(rows)
    df.insert(0, "contract_id", range(1, len(df) + 1))
    LOGGER.info("Built active_contracts: %d rows", len(df))
    return df


# --------------------------------------------------------------------------- #
# Database assembly
# --------------------------------------------------------------------------- #

def _create_schema(conn: sqlite3.Connection) -> None:
    """Create all five tables in dependency order with FK enforcement on."""
    conn.execute("PRAGMA foreign_keys = ON")
    cur = conn.cursor()
    for table in TABLE_ORDER:
        cur.execute(f"DROP TABLE IF EXISTS {table}")
        cur.execute(SCHEMA[table])
    conn.commit()
    LOGGER.info("Schema created: %s", ", ".join(TABLE_ORDER))


def _write_table(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> None:
    """Insert a DataFrame into an existing table, preserving the declared columns.

    ``if_exists='append'`` is used (not 'replace') so the explicit DDL — types,
    UNIQUE constraints and foreign keys — is the source of truth rather than
    pandas' inferred schema.
    """
    df.to_sql(table, conn, if_exists="append", index=False)
    LOGGER.info("Wrote %d rows -> %s", len(df), table)


def build_database(
    db_path: Path = DEFAULT_DB_PATH,
    overwrite: bool = False,
    trend: Optional[TrendConfig] = None,
) -> Path:
    """Build the full FarmRisk.AI SQLite database and return its path.

    The build is deterministic: a single seeded RNG flows through every
    generator, and the climate table is built first so the yield and contract
    tables can be coupled to it (hot/dry years -> lower yields -> higher
    premiums), keeping the mock data internally consistent.
    """
    trend = trend or TrendConfig()
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if db_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"{db_path} already exists. Pass overwrite=True (or --overwrite) to rebuild."
            )
        db_path.unlink()
        LOGGER.info("Removed existing database at %s", db_path)

    rng = _new_rng()

    # --- generate (climate first; yields & contracts depend on it) ---
    spatial_units = build_spatial_units()
    climate = build_climate_indices_historical(rng, trend)
    yields = build_historical_yields(rng, trend, climate)
    isimip = build_climate_isimip_parallel(rng, trend)
    contracts = build_active_contracts(rng, yields, isimip)

    frames: Dict[str, pd.DataFrame] = {
        "spatial_units": spatial_units,
        "historical_yields": yields,
        "climate_indices_historical": climate,
        "climate_isimip_parallel": isimip,
        "active_contracts": contracts,
    }

    # --- persist ---
    conn = sqlite3.connect(str(db_path))
    try:
        _create_schema(conn)
        conn.execute("PRAGMA foreign_keys = ON")
        for table in TABLE_ORDER:
            _write_table(conn, table, frames[table])
        conn.commit()

        # Integrity check: surfaces any orphaned foreign keys immediately.
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise sqlite3.IntegrityError(f"Foreign key violations detected: {violations}")
    finally:
        conn.close()

    LOGGER.info("Database build complete: %s", db_path)
    return db_path


def summarise_database(db_path: Path) -> pd.DataFrame:
    """Return a one-row-per-table summary (row counts) for quick visualisation."""
    conn = sqlite3.connect(str(db_path))
    try:
        rows = [
            {"table": t, "row_count": conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]}
            for t in TABLE_ORDER
        ]
    finally:
        conn.close()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Initialise the FarmRisk.AI parametric winter-wheat database."
    )
    p.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Output SQLite path (default: {DEFAULT_DB_PATH}).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild the database even if the file already exists.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Emit INFO-level build logs.",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    db_path = build_database(db_path=args.db, overwrite=args.overwrite)
    summary = summarise_database(db_path)
    print(f"\nFarmRisk.AI database built at: {db_path}\n")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
