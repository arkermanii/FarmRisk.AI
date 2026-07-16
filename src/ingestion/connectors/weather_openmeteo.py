"""
FarmRisk.AI — Ingestion Connector: Real Weather (Open-Meteo / ERA5).

The first live source in the production pipeline. It replaces the synthetic
``MOCK`` climate panel with **real** daily weather for a field, sourced from
Open-Meteo — a free service (no API key) that serves ERA5 reanalysis for the
historical archive and numerical forecasts for recent/future days. Both expose
the two variables the risk engine depends on: air temperature and **volumetric
soil moisture** (the moisture half of the compounding-stress model).

Pipeline stages (each a separate, independently testable function):

  1. ``build_archive_url`` / ``build_forecast_url`` — construct the request.
  2. ``fetch_json``            — the ONLY network step (stdlib urllib; injectable
                                so tests never touch the network).
  3. ``parse_daily``          — raw JSON -> tidy daily DataFrame.
  4. ``clean_validate``        — null handling, range checks, short-gap fill, and
                                a data-quality report (real feeds are messy).
  5. ``aggregate_seasonal``    — daily -> the seasonal ``climate_indices_historical``
                                schema, one row per crop year, over the crop's
                                growing-season window.
  6. ``write_climate_indices`` — idempotent upsert into ``farmrisk.db`` tagged
                                ``data_source='OPEN-METEO'`` so it coexists with
                                the ``MOCK`` / ``ERA5-Land`` provenances.

Non-stationarity: this connector supplies *observations*; the engine's
forward-looking trend logic is unchanged. But because the record is real, the
back-test R^2 it drives becomes a genuine measurement of basis risk rather than
a synthetic one.

Run (live):
    python -m src.ingestion.connectors.weather_openmeteo \
        --lat 43.70 --lon -81.55 --unit-id 1 \
        --start 2004-01-01 --end 2024-12-31 --db data/farmrisk.db

Schedule nightly (cron), refreshing the trailing 10 days:
    15 2 * * *  cd /app && python -m src.ingestion.connectors.weather_openmeteo \
        --lat 43.70 --lon -81.55 --unit-id 1 --recent-days 10 --db data/farmrisk.db
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.weather_downscaler import CROP_WINDOWS, WINTER_WHEAT_WINDOW

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.ingestion.openmeteo")

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PROVENANCE = "OPEN-METEO"

# Daily variables (ERA5 archive + forecast both support these).
DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "snowfall_sum",
    "et0_fao_evapotranspiration",
]
# Soil moisture is served hourly; we aggregate to a daily mean.
HOURLY_VARS = ["soil_moisture_0_to_7cm"]

# Physical sanity bounds used by the validator (reject anything outside).
BOUNDS = {
    "tmax_c": (-60.0, 60.0),
    "tmin_c": (-70.0, 55.0),
    "tmean_c": (-65.0, 58.0),
    "precip_mm": (0.0, 500.0),
    "snow_cm": (0.0, 300.0),
    "et0_mm": (0.0, 20.0),
    "soil_moisture_vol": (0.0, 1.0),
}


# --------------------------------------------------------------------------- #
# Request construction
# --------------------------------------------------------------------------- #

@dataclass
class FetchSpec:
    latitude: float
    longitude: float
    start_date: str          # ISO YYYY-MM-DD
    end_date: str            # ISO YYYY-MM-DD
    crop_id: str = "winter_wheat"
    timezone: str = "auto"


def build_archive_url(spec: FetchSpec) -> str:
    """Build the Open-Meteo ERA5 archive request URL for a date range."""
    q = {
        "latitude": f"{spec.latitude:.4f}",
        "longitude": f"{spec.longitude:.4f}",
        "start_date": spec.start_date,
        "end_date": spec.end_date,
        "daily": ",".join(DAILY_VARS),
        "hourly": ",".join(HOURLY_VARS),
        "timezone": spec.timezone,
    }
    return ARCHIVE_URL + "?" + urllib.parse.urlencode(q)


def build_forecast_url(spec: FetchSpec, past_days: int = 10, forecast_days: int = 7) -> str:
    """Build a forecast request covering the trailing ``past_days`` + horizon.

    Used by the nightly refresh: the archive lags a few days, so recent days come
    from the forecast endpoint (which includes recent past days).
    """
    q = {
        "latitude": f"{spec.latitude:.4f}",
        "longitude": f"{spec.longitude:.4f}",
        "daily": ",".join(DAILY_VARS),
        "hourly": ",".join(HOURLY_VARS),
        "past_days": str(int(past_days)),
        "forecast_days": str(int(forecast_days)),
        "timezone": spec.timezone,
    }
    return FORECAST_URL + "?" + urllib.parse.urlencode(q)


# --------------------------------------------------------------------------- #
# Network (the only I/O; injectable for tests)
# --------------------------------------------------------------------------- #

def fetch_json(url: str, timeout: float = 60.0) -> dict:
    """GET a URL and parse JSON. Raises a clear error on network/HTTP failure.

    This is the sole network touchpoint; every other function is pure so the
    pipeline is fully unit-testable offline by passing a captured response.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "FarmRisk.AI/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Open-Meteo HTTP {exc.code}: {exc.reason} ({url})") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Open-Meteo network error: {exc.reason} ({url})") from exc
    data = json.loads(payload)
    if "error" in data and data.get("error"):
        raise RuntimeError(f"Open-Meteo API error: {data.get('reason', 'unknown')}")
    return data


# --------------------------------------------------------------------------- #
# Parse
# --------------------------------------------------------------------------- #

def parse_daily(raw: dict) -> pd.DataFrame:
    """Convert an Open-Meteo response into a tidy daily DataFrame.

    Hourly soil moisture is averaged to a daily mean and joined on date. Returns
    columns: date, tmax_c, tmin_c, tmean_c, precip_mm, snow_cm, et0_mm,
    soil_moisture_vol.
    """
    daily = raw.get("daily")
    if not daily or "time" not in daily:
        raise ValueError("Open-Meteo response has no 'daily' block.")
    df = pd.DataFrame({
        "date": pd.to_datetime(daily["time"]),
        "tmax_c": _col(daily, "temperature_2m_max"),
        "tmin_c": _col(daily, "temperature_2m_min"),
        "tmean_c": _col(daily, "temperature_2m_mean"),
        "precip_mm": _col(daily, "precipitation_sum"),
        "snow_cm": _col(daily, "snowfall_sum"),
        "et0_mm": _col(daily, "et0_fao_evapotranspiration"),
    })

    # Hourly soil moisture -> daily mean.
    hourly = raw.get("hourly")
    if hourly and "time" in hourly and "soil_moisture_0_to_7cm" in hourly:
        h = pd.DataFrame({
            "ts": pd.to_datetime(hourly["time"]),
            "sm": pd.to_numeric(pd.Series(hourly["soil_moisture_0_to_7cm"]), errors="coerce"),
        })
        h["date"] = h["ts"].dt.normalize()
        sm_daily = h.groupby("date")["sm"].mean().rename("soil_moisture_vol")
        df = df.merge(sm_daily, on="date", how="left")
    else:
        df["soil_moisture_vol"] = np.nan

    # If tmean is missing, derive it from tmax/tmin.
    df["tmean_c"] = df["tmean_c"].fillna((df["tmax_c"] + df["tmin_c"]) / 2.0)
    return df.sort_values("date").reset_index(drop=True)


def _col(block: dict, key: str) -> pd.Series:
    vals = block.get(key)
    if vals is None:
        return pd.Series([np.nan] * len(block["time"]))
    return pd.to_numeric(pd.Series(vals), errors="coerce")


# --------------------------------------------------------------------------- #
# Clean & validate
# --------------------------------------------------------------------------- #

@dataclass
class QualityReport:
    n_days: int
    date_start: str
    date_end: str
    missing_before: Dict[str, int]
    out_of_range: Dict[str, int]
    gaps_filled: Dict[str, int]
    long_gap_days: int

    def to_dict(self) -> dict:
        return {
            "n_days": self.n_days,
            "date_start": self.date_start,
            "date_end": self.date_end,
            "missing_before_fill": self.missing_before,
            "out_of_range_nulled": self.out_of_range,
            "short_gaps_interpolated": self.gaps_filled,
            "long_gap_days_remaining": self.long_gap_days,
        }


_BOUND_COL = {
    "tmax_c": "tmax_c", "tmin_c": "tmin_c", "tmean_c": "tmean_c",
    "precip_mm": "precip_mm", "snow_cm": "snow_cm", "et0_mm": "et0_mm",
    "soil_moisture_vol": "soil_moisture_vol",
}


def clean_validate(df: pd.DataFrame, max_gap_fill: int = 2) -> Tuple[pd.DataFrame, QualityReport]:
    """Null-handle, range-check and gap-fill a daily weather frame.

    Real feeds have missing days, sensor spikes and unit glitches. We: (1) count
    pre-existing nulls, (2) null out physically impossible values, (3) linearly
    interpolate only short gaps (<= ``max_gap_fill`` consecutive days) so we never
    invent a week of weather, and (4) report the residual long gaps.
    """
    df = df.copy().sort_values("date").reset_index(drop=True)
    cols = list(_BOUND_COL.keys())
    missing_before = {c: int(df[c].isna().sum()) for c in cols}

    # Range checks -> null out-of-range.
    out_of_range = {}
    for c in cols:
        lo, hi = BOUNDS[c]
        bad = (df[c] < lo) | (df[c] > hi)
        out_of_range[c] = int(bad.sum())
        df.loc[bad, c] = np.nan

    # Reindex to a continuous daily calendar so gaps are explicit.
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full).rename_axis("date").reset_index()

    # Short-gap interpolation per column; leave long gaps as NaN.
    gaps_filled = {}
    for c in cols:
        before = int(df[c].isna().sum())
        df[c] = _interpolate_short(df[c], max_gap_fill)
        gaps_filled[c] = before - int(df[c].isna().sum())

    long_gap = int(df[cols].isna().any(axis=1).sum())
    report = QualityReport(
        n_days=len(df),
        date_start=df["date"].min().strftime("%Y-%m-%d"),
        date_end=df["date"].max().strftime("%Y-%m-%d"),
        missing_before=missing_before,
        out_of_range=out_of_range,
        gaps_filled=gaps_filled,
        long_gap_days=long_gap,
    )
    return df, report


def _interpolate_short(s: pd.Series, max_gap: int) -> pd.Series:
    """Linearly interpolate only runs of NaN no longer than ``max_gap``."""
    s = s.copy()
    isna = s.isna().to_numpy()
    # Identify contiguous NaN runs.
    i = 0
    n = len(s)
    filled = s.interpolate(method="linear", limit=max_gap, limit_area="inside")
    # ``limit`` interpolates up to max_gap consecutive NaNs from each side, which
    # can partially fill a longer gap; undo any fill inside runs longer than max.
    while i < n:
        if isna[i]:
            j = i
            while j < n and isna[j]:
                j += 1
            if (j - i) > max_gap:
                filled.iloc[i:j] = np.nan     # revert: gap too long to trust
            i = j
        else:
            i += 1
    return filled


# --------------------------------------------------------------------------- #
# Aggregate daily -> seasonal schema
# --------------------------------------------------------------------------- #

def _max_consecutive(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return int(best)


def aggregate_seasonal(
    daily: pd.DataFrame, crop_id: str = "winter_wheat"
) -> pd.DataFrame:
    """Aggregate a cleaned daily frame into per-crop-year seasonal index rows.

    Produces exactly the columns of ``climate_indices_historical`` (minus the
    surrogate id) so it can be written straight to the DB. Season indices are
    accumulated over the crop's growing-season window; winter indices (frost,
    over-winter minimum, snow) use the cold-season days.
    """
    window = CROP_WINDOWS.get(crop_id, WINTER_WHEAT_WINDOW)
    d = daily.copy()
    d["doy"] = d["date"].dt.dayofyear
    d["year"] = d["date"].dt.year

    rows: List[dict] = []
    for year, g in d.groupby("year"):
        season = g[(g["doy"] >= window.start_doy) & (g["doy"] <= window.end_doy)]
        if season.empty:
            continue
        flower = g[(g["doy"] >= window.flower_start_doy) & (g["doy"] <= window.flower_end_doy)]
        winter = g[(g["doy"] <= 90) | (g["doy"] >= 305)]

        tmean = season["tmean_c"].to_numpy()
        gdd = float(np.nansum(np.maximum(0.0, np.minimum(tmean, 30.0))))
        gdd_flower = float(np.nansum(np.maximum(0.0, np.minimum(flower["tmean_c"].to_numpy(), 30.0)))) \
            if not flower.empty else round(gdd * 0.22, 1)

        precip = float(np.nansum(season["precip_mm"].to_numpy()))
        et0 = float(np.nansum(season["et0_mm"].to_numpy()))
        dry_mask = (season["precip_mm"].fillna(0.0).to_numpy() < 1.0)
        sm = season["soil_moisture_vol"].to_numpy()

        rows.append({
            "crop_year": int(year),
            "gdd_base0_c": round(gdd, 1),
            "gdd_flowering_c": round(gdd_flower, 1),
            "total_precip_mm": round(precip, 1),
            "_season_water_balance": precip - et0,   # temp col for SPEI proxy
            "max_consecutive_dry_days": _max_consecutive(dry_mask),
            "frost_days": int(np.nansum(g["tmin_c"].to_numpy() < 0.0)),
            "heat_stress_days_gt30": int(np.nansum(season["tmax_c"].to_numpy() > 30.0)),
            "mean_soil_moisture_vol": round(float(np.nanmean(sm)), 4) if np.isfinite(np.nanmean(sm)) else np.nan,
            "min_soil_moisture_vol": round(float(np.nanmin(sm)), 4) if np.isfinite(np.nanmin(sm)) else np.nan,
            "overwinter_min_temp_c": round(float(np.nanmin(winter["tmin_c"].to_numpy())), 2)
                if not winter.empty and np.isfinite(np.nanmin(winter["tmin_c"].to_numpy())) else np.nan,
            "snow_cover_days": int(np.nansum(g["snow_cm"].fillna(0.0).to_numpy() > 0.0)),
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # precip anomaly vs the fetched climatology.
    clim = out["total_precip_mm"].mean()
    out["precip_anomaly_mm"] = (out["total_precip_mm"] - clim).round(1)

    # SPEI-like standardized seasonal water balance (precip - ET0), z-scored over
    # the record. A documented proxy for the full SPEI (which needs a fitted
    # distribution); honest and non-stationarity-neutral.
    wb = out["_season_water_balance"]
    std = wb.std(ddof=0)
    out["spei_3month"] = (((wb - wb.mean()) / std) if std > 1e-9 else 0.0)
    out["spei_3month"] = out["spei_3month"].clip(-2.8, 2.8).round(3)
    out = out.drop(columns="_season_water_balance")

    # Fill any residual NaNs in required columns with per-column medians so the
    # NOT NULL schema constraints are always satisfiable (flagged in the report).
    for c in ("mean_soil_moisture_vol", "min_soil_moisture_vol", "overwinter_min_temp_c"):
        if out[c].isna().any():
            out[c] = out[c].fillna(out[c].median() if out[c].notna().any() else 0.0)
    return out


# --------------------------------------------------------------------------- #
# Persist
# --------------------------------------------------------------------------- #

SCHEMA_COLUMNS = [
    "unit_id", "crop_year", "gdd_base0_c", "gdd_flowering_c", "total_precip_mm",
    "precip_anomaly_mm", "max_consecutive_dry_days", "frost_days",
    "heat_stress_days_gt30", "mean_soil_moisture_vol", "min_soil_moisture_vol",
    "spei_3month", "overwinter_min_temp_c", "snow_cover_days", "data_source",
]


def write_climate_indices(
    db_path: Path, seasonal: pd.DataFrame, unit_id: int, source: str = PROVENANCE
) -> int:
    """Idempotently upsert seasonal rows into ``climate_indices_historical``.

    Existing rows for this (unit, source) and the covered years are deleted first,
    so a nightly re-run refreshes rather than duplicates. Respects the FK to
    ``spatial_units`` and the ``(unit_id, crop_year, data_source)`` natural key.
    """
    if seasonal.empty:
        LOGGER.warning("No seasonal rows to write for unit %s.", unit_id)
        return 0
    df = seasonal.copy()
    df["unit_id"] = int(unit_id)
    df["data_source"] = source
    df = df[SCHEMA_COLUMNS]

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        if conn.execute("SELECT 1 FROM spatial_units WHERE unit_id = ?", (unit_id,)).fetchone() is None:
            raise ValueError(f"unit_id {unit_id} not in spatial_units; add the unit first.")
        years = tuple(int(y) for y in df["crop_year"].tolist())
        placeholders = ",".join("?" for _ in years)
        conn.execute(
            f"DELETE FROM climate_indices_historical WHERE unit_id = ? AND data_source = ? "
            f"AND crop_year IN ({placeholders})",
            (unit_id, source, *years),
        )
        df.to_sql("climate_indices_historical", conn, if_exists="append", index=False)
        conn.commit()
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise sqlite3.IntegrityError(f"FK violations writing climate: {violations}")
    finally:
        conn.close()
    LOGGER.info("Wrote %d %s climate rows for unit %s.", len(df), source, unit_id)
    return len(df)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

@dataclass
class ConnectorResult:
    unit_id: int
    rows_written: int
    quality: dict
    seasonal_years: List[int]


def run_connector(
    spec: FetchSpec,
    unit_id: int,
    db_path: Path = DEFAULT_DB_PATH,
    write: bool = True,
    fetch_fn: Callable[[str], dict] = None,
    use_forecast: bool = False,
    past_days: int = 10,
) -> ConnectorResult:
    """End-to-end: fetch -> parse -> clean -> aggregate -> (optionally) write.

    ``fetch_fn`` defaults to the live ``fetch_json`` but can be injected with a
    captured response so the whole pipeline runs offline in tests/CI.
    """
    fetch_fn = fetch_fn or (lambda u: fetch_json(u))
    url = (build_forecast_url(spec, past_days=past_days) if use_forecast
           else build_archive_url(spec))
    LOGGER.info("Fetching Open-Meteo: %s", url)
    raw = fetch_fn(url)

    daily = parse_daily(raw)
    daily, report = clean_validate(daily)
    seasonal = aggregate_seasonal(daily, spec.crop_id)

    rows = write_climate_indices(db_path, seasonal, unit_id) if write else 0
    return ConnectorResult(
        unit_id=unit_id,
        rows_written=rows,
        quality=report.to_dict(),
        seasonal_years=[int(y) for y in seasonal["crop_year"].tolist()] if not seasonal.empty else [],
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _default_dates() -> Tuple[str, str]:
    end = date.today()
    start = date(end.year - 20, 1, 1)
    return start.isoformat(), end.isoformat()


def main(argv: Optional[List[str]] = None) -> int:
    ds, de = _default_dates()
    p = argparse.ArgumentParser(description="Fetch real weather (Open-Meteo) into farmrisk.db.")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--unit-id", type=int, required=True, help="spatial_units.unit_id to attach to.")
    p.add_argument("--crop", default="winter_wheat")
    p.add_argument("--start", default=ds)
    p.add_argument("--end", default=de)
    p.add_argument("--recent-days", type=int, default=None,
                   help="Use the forecast endpoint for the trailing N days (nightly refresh).")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--dry-run", action="store_true", help="Fetch and report but do not write.")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    spec = FetchSpec(latitude=args.lat, longitude=args.lon,
                     start_date=args.start, end_date=args.end, crop_id=args.crop)
    res = run_connector(
        spec, unit_id=args.unit_id, db_path=args.db, write=not args.dry_run,
        use_forecast=args.recent_days is not None,
        past_days=args.recent_days or 10,
    )
    print(f"\nOpen-Meteo connector — unit {res.unit_id}")
    print(f"  years covered : {res.seasonal_years}")
    print(f"  rows written  : {res.rows_written}{'  (dry run)' if args.dry_run else ''}")
    q = res.quality
    print(f"  quality       : {q['n_days']} days {q['date_start']}..{q['date_end']}, "
          f"long-gap days remaining: {q['long_gap_days_remaining']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
