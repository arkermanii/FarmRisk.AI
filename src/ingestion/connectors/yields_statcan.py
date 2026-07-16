"""
FarmRisk.AI — Ingestion Connector: Live Crop Yields (Statistics Canada WDS).

The second live source. Where ``omafra_parser.py`` loads a static OMAFRA CSV,
this connector pulls yields (and areas) from the **Statistics Canada Web Data
Service** — a free, no-key REST API — so the calibration anchor auto-refreshes
each season instead of depending on a manually re-downloaded file.

StatCan publishes each time series as a numbered *vector*. You map each insured
unit to its yield / seeded-area / harvested-area vectors once; the connector then
fetches the latest N years, cleans them, converts units, combines them into the
``historical_yields`` schema and writes them under ``data_source='STATCAN'`` so
they coexist with the ``MOCK`` and ``OMAFRA`` provenances.

Pipeline stages (each independently testable):
  1. ``build_vectors_request``  — construct the WDS request (URL + JSON body).
  2. ``fetch_vectors``          — the ONLY network step (stdlib urllib; injectable).
  3. ``parse_vectors``          — WDS JSON -> tidy (vector, year, value) frame.
  4. ``combine_series``         — join yield + areas per unit-year; unit convert.
  5. ``clean_validate``         — range checks, dedupe, a data-quality report.
  6. ``derive_and_write``       — per-unit detrend + anomaly, idempotent upsert.

Non-stationarity: detrended yield and anomaly are taken against a per-unit linear
technological trend fitted to the real series (matching ``omafra_parser`` and the
engine's rule 3), never a flat historical mean.

Finding vector IDs: browse the table on statcan.gc.ca (e.g. table 32-10-0359,
"Estimated areas, yield, production of principal field crops"), add your
province/crop/measure filters, and copy the vector number shown for each series.

Run (live):
    python -m src.ingestion.connectors.yields_statcan \
        --map "1:32164132:32164000:32164066" --latest 21 \
        --yield-unit kg_per_ha --db data/farmrisk.db
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.pricing.backtest import ols_trend

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.ingestion.statcan")

WDS_VECTORS_URL = (
    "https://www150.statcan.gc.ca/t1/wds/rest/getDataFromVectorsAndLatestNPeriods"
)
PROVENANCE = "STATCAN"

# Yield unit -> factor to tonnes/hectare.
YIELD_TO_T_HA = {
    "t_per_ha": 1.0,
    "kg_per_ha": 1.0 / 1000.0,
    "bu_per_ac_wheat": 0.0672511,   # winter-wheat bushels/acre -> t/ha (fixed)
}
# Area unit -> factor to hectares.
AREA_TO_HA = {
    "ha": 1.0,
    "acres": 0.40468564,
}

# Physical sanity bounds.
YIELD_BOUNDS_T_HA = (0.3, 15.0)
AREA_BOUNDS_HA = (0.0, 5_000_000.0)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

@dataclass
class UnitVectors:
    """StatCan vector ids for one insured unit."""
    unit_id: int
    yield_vector: int
    seeded_vector: Optional[int] = None      # optional; defaults to harvested
    harvested_vector: Optional[int] = None   # optional; defaults to seeded

    def all_vectors(self) -> List[int]:
        vs = [self.yield_vector]
        if self.seeded_vector:
            vs.append(self.seeded_vector)
        if self.harvested_vector:
            vs.append(self.harvested_vector)
        return vs


# --------------------------------------------------------------------------- #
# Request construction
# --------------------------------------------------------------------------- #

def build_vectors_request(
    units: List[UnitVectors], latest_n: int = 21
) -> Tuple[str, List[dict]]:
    """Return (url, JSON body) for the WDS latest-N-periods vector call."""
    vectors = sorted({v for u in units for v in u.all_vectors()})
    body = [{"vectorId": int(v), "latestN": int(latest_n)} for v in vectors]
    return WDS_VECTORS_URL, body


# --------------------------------------------------------------------------- #
# Network (only I/O; injectable)
# --------------------------------------------------------------------------- #

def fetch_vectors(url: str, body: List[dict], timeout: float = 60.0) -> list:
    """POST the vector request to WDS and return parsed JSON. Sole network step."""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "FarmRisk.AI/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"StatCan HTTP {exc.code}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"StatCan network error: {exc.reason}") from exc
    return json.loads(payload)


# --------------------------------------------------------------------------- #
# Parse
# --------------------------------------------------------------------------- #

def parse_vectors(raw: list) -> pd.DataFrame:
    """Flatten a WDS vector response into columns: vector, year, value.

    WDS returns one object per vector, each with a ``vectorDataPoint`` list of
    ``{refPer, value, ...}``. Failed vectors (status != SUCCESS) are logged and
    skipped rather than aborting the batch.
    """
    rows: List[dict] = []
    for item in raw:
        if item.get("status") != "SUCCESS":
            LOGGER.warning("StatCan vector failed: %s", item.get("object"))
            continue
        obj = item["object"]
        vec = int(obj["vectorId"])
        for dp in obj.get("vectorDataPoint", []):
            ref = dp.get("refPer", "")
            year = int(ref[:4]) if ref[:4].isdigit() else None
            val = dp.get("value")
            if year is None or val is None:
                continue
            rows.append({"vector": vec, "year": year, "value": float(val)})
    if not rows:
        raise RuntimeError("No usable data points parsed from the StatCan response.")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Combine + convert
# --------------------------------------------------------------------------- #

def combine_series(
    parsed: pd.DataFrame,
    units: List[UnitVectors],
    yield_unit: str = "kg_per_ha",
    area_unit: str = "ha",
) -> pd.DataFrame:
    """Join yield/seeded/harvested vectors per unit-year and convert to metric.

    Returns columns: unit_id, crop_year, yield_t_ha, planted_area_ha,
    harvested_area_ha. Where a unit has no seeded (or no harvested) vector, the
    available area is used for both.
    """
    yf = YIELD_TO_T_HA.get(yield_unit)
    af = AREA_TO_HA.get(area_unit)
    if yf is None:
        raise ValueError(f"Unknown yield_unit {yield_unit!r}; options: {list(YIELD_TO_T_HA)}")
    if af is None:
        raise ValueError(f"Unknown area_unit {area_unit!r}; options: {list(AREA_TO_HA)}")

    lut = {(int(r.vector), int(r.year)): float(r.value) for r in parsed.itertuples()}
    years = sorted(parsed["year"].unique())
    rows: List[dict] = []
    for u in units:
        for y in years:
            yv = lut.get((u.yield_vector, y))
            if yv is None:
                continue
            seeded = lut.get((u.seeded_vector, y)) if u.seeded_vector else None
            harvested = lut.get((u.harvested_vector, y)) if u.harvested_vector else None
            if seeded is None:
                seeded = harvested
            if harvested is None:
                harvested = seeded
            if seeded is None:               # no area at all -> cannot size exposure
                continue
            rows.append({
                "unit_id": u.unit_id,
                "crop_year": y,
                "yield_t_ha": round(yv * yf, 4),
                "planted_area_ha": round(seeded * af, 2),
                "harvested_area_ha": round(harvested * af, 2),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Clean & validate
# --------------------------------------------------------------------------- #

@dataclass
class QualityReport:
    n_input: int
    n_kept: int
    dropped_out_of_range: int
    dropped_duplicate: int
    units: List[int]
    years: Tuple[int, int]

    def to_dict(self) -> dict:
        return {
            "n_input_rows": self.n_input,
            "n_kept": self.n_kept,
            "dropped_out_of_range": self.dropped_out_of_range,
            "dropped_duplicate": self.dropped_duplicate,
            "units": self.units,
            "year_range": list(self.years) if self.n_kept else [],
        }


def clean_validate(df: pd.DataFrame) -> Tuple[pd.DataFrame, QualityReport]:
    """Range-check and de-duplicate combined rows before they reach the DB."""
    n_in = len(df)
    if df.empty:
        return df, QualityReport(0, 0, 0, 0, [], (0, 0))

    ylo, yhi = YIELD_BOUNDS_T_HA
    alo, ahi = AREA_BOUNDS_HA
    ok = (
        df["yield_t_ha"].between(ylo, yhi)
        & df["planted_area_ha"].between(alo, ahi)
        & df["harvested_area_ha"].between(alo, ahi)
        & (df["harvested_area_ha"] <= df["planted_area_ha"] * 1.02 + 1.0)  # harvested <= seeded
    )
    dropped_range = int((~ok).sum())
    df = df[ok].copy()

    before = len(df)
    df = df.drop_duplicates(subset=["unit_id", "crop_year"], keep="last")
    dropped_dupe = before - len(df)

    df = df.sort_values(["unit_id", "crop_year"]).reset_index(drop=True)
    yrs = (int(df["crop_year"].min()), int(df["crop_year"].max())) if len(df) else (0, 0)
    report = QualityReport(
        n_input=n_in, n_kept=len(df),
        dropped_out_of_range=dropped_range, dropped_duplicate=dropped_dupe,
        units=sorted(int(u) for u in df["unit_id"].unique()), years=yrs,
    )
    return df, report


# --------------------------------------------------------------------------- #
# Derive non-stationary columns + write
# --------------------------------------------------------------------------- #

SCHEMA_COLUMNS = [
    "unit_id", "crop_year", "crop_type", "planted_area_ha", "harvested_area_ha",
    "yield_t_ha", "production_t", "detrended_yield_t_ha", "yield_anomaly_pct",
    "data_source",
]


def derive_and_write(
    df: pd.DataFrame, db_path: Path, crop_type: str = "winter_wheat",
    source: str = PROVENANCE, write: bool = True,
) -> int:
    """Add production/detrend/anomaly columns and idempotently upsert.

    Per-unit linear technology trend gives the non-stationary detrended yield and
    the percent anomaly against that trend (not a flat mean).
    """
    if df.empty:
        LOGGER.warning("No yield rows to write.")
        return 0
    df = df.copy()
    df["crop_type"] = crop_type
    df["production_t"] = (df["yield_t_ha"] * df["harvested_area_ha"]).round(1)
    df["data_source"] = source

    # Per-unit detrend + anomaly.
    det = np.zeros(len(df))
    anom = np.zeros(len(df))
    for u, g in df.groupby("unit_id"):
        years = g["crop_year"].to_numpy(dtype="float64")
        y = g["yield_t_ha"].to_numpy(dtype="float64")
        slope, intercept = ols_trend(years, y)
        trend = slope * years + intercept
        det[g.index] = np.round(y - (slope * (years - years.min())), 3)
        anom[g.index] = np.round((y - trend) / np.where(trend == 0, np.nan, trend) * 100.0, 2)
    df["detrended_yield_t_ha"] = det
    df["yield_anomaly_pct"] = np.nan_to_num(anom)

    df = df[SCHEMA_COLUMNS]
    if not write:
        return len(df)

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        units = tuple(int(u) for u in df["unit_id"].unique())
        for u in units:
            if conn.execute("SELECT 1 FROM spatial_units WHERE unit_id=?", (u,)).fetchone() is None:
                raise ValueError(f"unit_id {u} not in spatial_units.")
        # Idempotent: clear this provenance for the covered units/crop first.
        ph = ",".join("?" for _ in units)
        conn.execute(
            f"DELETE FROM historical_yields WHERE data_source=? AND crop_type=? "
            f"AND unit_id IN ({ph})",
            (source, crop_type, *units),
        )
        df.to_sql("historical_yields", conn, if_exists="append", index=False)
        conn.commit()
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise sqlite3.IntegrityError(f"FK violations writing yields: {violations}")
    finally:
        conn.close()
    LOGGER.info("Wrote %d %s yield rows.", len(df), source)
    return len(df)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

@dataclass
class ConnectorResult:
    rows_written: int
    quality: dict


def run_connector(
    units: List[UnitVectors],
    db_path: Path = DEFAULT_DB_PATH,
    latest_n: int = 21,
    yield_unit: str = "kg_per_ha",
    area_unit: str = "ha",
    crop_type: str = "winter_wheat",
    write: bool = True,
    fetch_fn: Callable[[str, list], list] = None,
) -> ConnectorResult:
    """End-to-end: request -> fetch -> parse -> combine -> clean -> write.

    ``fetch_fn`` defaults to the live ``fetch_vectors`` but can be injected with a
    captured response so the pipeline runs offline in tests/CI.
    """
    fetch_fn = fetch_fn or fetch_vectors
    url, body = build_vectors_request(units, latest_n)
    LOGGER.info("StatCan request: %d vectors, latest %d periods", len(body), latest_n)
    raw = fetch_fn(url, body)

    parsed = parse_vectors(raw)
    combined = combine_series(parsed, units, yield_unit, area_unit)
    cleaned, report = clean_validate(combined)
    rows = derive_and_write(cleaned, db_path, crop_type, write=write)
    return ConnectorResult(rows_written=rows, quality=report.to_dict())


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _parse_map(spec: str) -> UnitVectors:
    """Parse 'unit:yield[:seeded[:harvested]]' into a UnitVectors."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) < 2:
        raise argparse.ArgumentTypeError(f"Bad --map entry {spec!r}; want unit:yield[:seeded[:harvested]]")
    unit = int(parts[0]); yv = int(parts[1])
    seeded = int(parts[2]) if len(parts) > 2 and parts[2] else None
    harvested = int(parts[3]) if len(parts) > 3 and parts[3] else None
    return UnitVectors(unit_id=unit, yield_vector=yv, seeded_vector=seeded, harvested_vector=harvested)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Fetch real crop yields from StatCan into farmrisk.db.")
    p.add_argument("--map", action="append", required=True, type=_parse_map,
                   help="Per unit: 'unit_id:yield_vec[:seeded_vec[:harvested_vec]]' (repeatable).")
    p.add_argument("--latest", type=int, default=21, help="Latest N periods to fetch.")
    p.add_argument("--yield-unit", default="kg_per_ha", choices=list(YIELD_TO_T_HA))
    p.add_argument("--area-unit", default="ha", choices=list(AREA_TO_HA))
    p.add_argument("--crop", default="winter_wheat")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    res = run_connector(
        units=args.map, db_path=args.db, latest_n=args.latest,
        yield_unit=args.yield_unit, area_unit=args.area_unit,
        crop_type=args.crop, write=not args.dry_run,
    )
    q = res.quality
    print(f"\nStatCan yields connector")
    print(f"  kept {q['n_kept']}/{q['n_input_rows']} rows  "
          f"(dropped {q['dropped_out_of_range']} out-of-range, {q['dropped_duplicate']} dup)")
    print(f"  units {q['units']}  years {q['year_range']}")
    print(f"  rows written: {res.rows_written}{'  (dry run)' if args.dry_run else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
