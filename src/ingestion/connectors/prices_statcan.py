"""
FarmRisk.AI — Ingestion Connector: Commodity Prices (Statistics Canada WDS).

The fourth live source, and the one that closes the revenue loop: risk is loss of
*income*, and income = yield x **price**. The loss model currently prices revenue
off a hardcoded constant (285 CAD/t); this connector replaces it with real farm
crop prices from the same free StatCan Web Data Service used for yields.

It deliberately reuses the yields connector's proven, tested network + parse
layer (``fetch_vectors`` / ``parse_vectors``) — one WDS client, two sources — and
adds only the price-specific concerns: monthly -> annual aggregation, unit
conversion (CAD/bu -> CAD/t), a ``commodity_prices`` table, and a
``latest_price`` getter the pricing engine can call.

Pipeline stages:
  1. ``build_price_request``  — map each crop to its price vector.
  2. ``fetch_vectors``        — reused WDS network step (injectable).
  3. ``parse_vectors``        — reused WDS parser -> (vector, year, value).
  4. ``aggregate_annual``     — monthly points -> one annual price per crop-year.
  5. ``clean_validate``       — range checks + a quality report.
  6. ``ensure_table`` / ``write`` — idempotent upsert with provenance.
  7. ``latest_price``         — read the most recent real price for a crop.

Finding vector IDs: table 32-10-0077 ("Farm product prices, crops and
livestock") on statcan.gc.ca; filter to your crop and copy each vector number.

Run (live):
    python -m src.ingestion.connectors.prices_statcan \
        --map "winter_wheat:1234567" --price-unit cad_per_t --latest 21 \
        --db data/farmrisk.db
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Reuse the WDS network + parse layer already built and tested for yields.
from src.ingestion.connectors.yields_statcan import (
    WDS_VECTORS_URL, fetch_vectors, parse_vectors,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.ingestion.prices")

PROVENANCE = "STATCAN"

# Price unit -> factor to CAD per tonne. Winter wheat: 1 t = 36.7437 bu (60 lb/bu).
PRICE_TO_CAD_PER_T = {
    "cad_per_t": 1.0,
    "cad_per_bu_wheat": 36.7437,
    "cents_per_bu_wheat": 0.367437,
}
PRICE_BOUNDS_CAD_T = (50.0, 2000.0)
DEFAULT_FALLBACK_PRICE = 285.0    # matches the engine's prior hardcoded constant


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

@dataclass
class CropPriceVector:
    crop_id: str
    price_vector: int


def build_price_request(crops: List[CropPriceVector], latest_n: int = 21
                        ) -> Tuple[str, List[dict]]:
    """Return (url, body) for the WDS latest-N-periods price request."""
    vectors = sorted({c.price_vector for c in crops})
    body = [{"vectorId": int(v), "latestN": int(latest_n)} for v in vectors]
    return WDS_VECTORS_URL, body


# --------------------------------------------------------------------------- #
# Aggregate monthly -> annual
# --------------------------------------------------------------------------- #

def aggregate_annual(
    parsed: pd.DataFrame, crops: List[CropPriceVector],
    price_unit: str = "cad_per_t", how: str = "mean",
) -> pd.DataFrame:
    """Collapse (possibly monthly) price points into one annual price per crop-year.

    ``how`` is 'mean' (annual average, the default) or 'last' (year-end price).
    Returns columns: crop_id, price_year, price_cad_per_t.
    """
    factor = PRICE_TO_CAD_PER_T.get(price_unit)
    if factor is None:
        raise ValueError(f"Unknown price_unit {price_unit!r}; options: {list(PRICE_TO_CAD_PER_T)}")
    vec_to_crop = {c.price_vector: c.crop_id for c in crops}

    df = parsed[parsed["vector"].isin(vec_to_crop)].copy()
    if df.empty:
        return pd.DataFrame(columns=["crop_id", "price_year", "price_cad_per_t"])
    df["crop_id"] = df["vector"].map(vec_to_crop)
    df["value_t"] = df["value"] * factor

    agg = "mean" if how == "mean" else "last"
    out = (df.sort_values("year")
             .groupby(["crop_id", "year"])["value_t"].agg(agg)
             .reset_index()
             .rename(columns={"year": "price_year", "value_t": "price_cad_per_t"}))
    out["price_cad_per_t"] = out["price_cad_per_t"].round(2)
    return out


# --------------------------------------------------------------------------- #
# Clean & validate
# --------------------------------------------------------------------------- #

@dataclass
class QualityReport:
    n_input: int
    n_kept: int
    dropped_out_of_range: int
    crops: List[str]
    years: Tuple[int, int]

    def to_dict(self) -> dict:
        return {
            "n_input_rows": self.n_input, "n_kept": self.n_kept,
            "dropped_out_of_range": self.dropped_out_of_range,
            "crops": self.crops,
            "year_range": list(self.years) if self.n_kept else [],
        }


def clean_validate(df: pd.DataFrame) -> Tuple[pd.DataFrame, QualityReport]:
    """Range-check annual prices before they reach the DB."""
    n_in = len(df)
    if df.empty:
        return df, QualityReport(0, 0, 0, [], (0, 0))
    lo, hi = PRICE_BOUNDS_CAD_T
    ok = df["price_cad_per_t"].between(lo, hi)
    dropped = int((~ok).sum())
    df = df[ok].copy().sort_values(["crop_id", "price_year"]).reset_index(drop=True)
    yrs = (int(df["price_year"].min()), int(df["price_year"].max())) if len(df) else (0, 0)
    return df, QualityReport(n_in, len(df), dropped,
                             sorted(df["crop_id"].unique().tolist()), yrs)


# --------------------------------------------------------------------------- #
# Persist
# --------------------------------------------------------------------------- #

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS commodity_prices (
    price_id         INTEGER PRIMARY KEY,
    crop_id          TEXT    NOT NULL,
    price_year       INTEGER NOT NULL,
    price_cad_per_t  REAL    NOT NULL,
    price_type       TEXT    NOT NULL DEFAULT 'farmgate_annual',
    data_source      TEXT    NOT NULL DEFAULT 'STATCAN',
    UNIQUE (crop_id, price_year, price_type, data_source)
)
"""

WRITE_COLUMNS = ["crop_id", "price_year", "price_cad_per_t", "price_type", "data_source"]


def ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(_CREATE_SQL)
    conn.commit()


def write_prices(
    db_path: Path, df: pd.DataFrame,
    price_type: str = "farmgate_annual", source: str = PROVENANCE,
) -> int:
    """Idempotently upsert annual prices (creates the table on first run)."""
    if df.empty:
        LOGGER.warning("No prices to write.")
        return 0
    out = df.copy()
    out["price_type"] = price_type
    out["data_source"] = source
    out = out[WRITE_COLUMNS]

    conn = sqlite3.connect(str(db_path))
    try:
        ensure_table(conn)
        for crop in out["crop_id"].unique():
            years = tuple(int(y) for y in out.loc[out["crop_id"] == crop, "price_year"])
            ph = ",".join("?" for _ in years)
            conn.execute(
                f"DELETE FROM commodity_prices WHERE crop_id=? AND price_type=? "
                f"AND data_source=? AND price_year IN ({ph})",
                (crop, price_type, source, *years),
            )
        out.to_sql("commodity_prices", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()
    LOGGER.info("Wrote %d %s price rows.", len(out), source)
    return len(out)


def latest_price(
    db_path: Path, crop_id: str, on_or_before_year: Optional[int] = None,
    fallback: float = DEFAULT_FALLBACK_PRICE,
) -> float:
    """Most recent real price (CAD/t) for a crop, for the pricing/loss engine.

    Returns ``fallback`` if the table or a matching row does not exist, so the
    engine degrades gracefully to its prior constant rather than failing.
    """
    if not Path(db_path).exists():
        return fallback              # no DB file yet -> degrade to the constant
    conn = sqlite3.connect(str(db_path))
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='commodity_prices'"
        ).fetchone()
        if not exists:
            return fallback
        if on_or_before_year is not None:
            row = conn.execute(
                "SELECT price_cad_per_t FROM commodity_prices WHERE crop_id=? "
                "AND price_year<=? ORDER BY price_year DESC LIMIT 1",
                (crop_id, on_or_before_year),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT price_cad_per_t FROM commodity_prices WHERE crop_id=? "
                "ORDER BY price_year DESC LIMIT 1", (crop_id,),
            ).fetchone()
    finally:
        conn.close()
    return float(row[0]) if row else fallback


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

@dataclass
class ConnectorResult:
    rows_written: int
    quality: dict


def run_connector(
    crops: List[CropPriceVector],
    db_path: Path = DEFAULT_DB_PATH,
    latest_n: int = 21,
    price_unit: str = "cad_per_t",
    how: str = "mean",
    write: bool = True,
    fetch_fn: Callable[[str, list], list] = None,
) -> ConnectorResult:
    """End-to-end: request -> fetch -> parse -> annual -> clean -> write."""
    fetch_fn = fetch_fn or fetch_vectors
    url, body = build_price_request(crops, latest_n)
    LOGGER.info("StatCan price request: %d vectors, latest %d periods", len(body), latest_n)
    raw = fetch_fn(url, body)

    parsed = parse_vectors(raw)
    annual = aggregate_annual(parsed, crops, price_unit=price_unit, how=how)
    cleaned, report = clean_validate(annual)
    rows = write_prices(db_path, cleaned) if write else 0
    return ConnectorResult(rows_written=rows, quality=report.to_dict())


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _parse_map(spec: str) -> CropPriceVector:
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Bad --map entry {spec!r}; want crop_id:price_vector")
    return CropPriceVector(crop_id=parts[0], price_vector=int(parts[1]))


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Fetch real farm crop prices from StatCan into farmrisk.db.")
    p.add_argument("--map", action="append", required=True, type=_parse_map,
                   help="'crop_id:price_vector' (repeatable).")
    p.add_argument("--latest", type=int, default=21)
    p.add_argument("--price-unit", default="cad_per_t", choices=list(PRICE_TO_CAD_PER_T))
    p.add_argument("--how", default="mean", choices=["mean", "last"])
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    res = run_connector(
        crops=args.map, db_path=args.db, latest_n=args.latest,
        price_unit=args.price_unit, how=args.how, write=not args.dry_run,
    )
    q = res.quality
    print(f"\nStatCan prices connector")
    print(f"  kept {q['n_kept']}/{q['n_input_rows']}  (dropped {q['dropped_out_of_range']} out-of-range)")
    print(f"  crops {q['crops']}  years {q['year_range']}")
    print(f"  rows written: {res.rows_written}{'  (dry run)' if args.dry_run else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
