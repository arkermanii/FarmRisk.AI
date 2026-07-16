"""
FarmRisk.AI — Ingestion: Schema Migration 002 (geospatial polygons, phenology
stages, and historical claims).

The Phase-0 initialiser (``database_initializer.py``) anchors every table on a
county *centroid*. The B2B risk API, however, prices at **asset level** and its
``POST /v1/risk-score`` contract accepts a **GeoJSON polygon**, a crop id and a
planting date. This migration closes three gaps against that contract without
rewriting the existing schema:

  1. ``asset_geometries``       — the polygon field boundary for a single insured
                                  asset (stored as GeoJSON TEXT), its derived
                                  centroid and area (computed here in pure Python
                                  so the module carries no geopandas/shapely
                                  dependency), plus the crop id and planting date
                                  the digital twin needs. Each asset hangs off a
                                  parent ``spatial_units.unit_id`` so the county
                                  climate panel is reusable, while basis risk is
                                  tracked at the finer asset scale.
  2. ``crop_phenology_stages``  — the thermal-time (GDD) definition of each crop's
                                  growth stages. This is the lookup the
                                  process-based digital twin reads to locate the
                                  flowering / grain-fill windows, rather than
                                  hard-coding them in engine code.
  3. ``historical_claims``      — realised indemnity history joined to the modelled
                                  index, carrying the per-record basis error
                                  ``epsilon = |Y_actual - Y_index|``. This is the
                                  table the back-testing module regresses over to
                                  calibrate the R^2 target and minimise basis risk.

Design rules honoured (FarmRisk.AI engine spec):
  * Non-destructive & idempotent. Existing tables and rows are never dropped;
    every object is created with ``IF NOT EXISTS`` and re-running the migration
    is a no-op. A ``schema_migrations`` ledger records what has been applied.
  * Non-stationarity. ``crop_phenology_stages`` carries an explicit
    ``gdd_trend_shift_per_year`` hook so flowering thermal targets can drift with
    a warming season instead of being frozen to a historical calendar date, and
    ``asset_geometries`` stores the planting date as a *dynamic biofix* rather
    than assuming a fixed sowing day.
  * No placeholders. Geometry math, seeding and integrity checks are fully
    implemented.

CLI:
    python -m src.ingestion.schema_migration --db data/farmrisk.db --seed
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.ingestion.migration")

MIGRATION_ID = "002_geospatial_phenology_claims"

# Mean Earth radius (km) for the equirectangular area/centroid approximation.
_EARTH_RADIUS_KM = 6371.0088


# --------------------------------------------------------------------------- #
# Pure-Python geometry (no shapely / geopandas dependency)
# --------------------------------------------------------------------------- #

def _iter_polygon_rings(geometry: dict) -> List[List[Tuple[float, float]]]:
    """Yield exterior rings as lists of (lon, lat) tuples for Polygon/MultiPolygon.

    Only exterior rings are used for centroid/area (holes are rare in field
    boundaries and, if present, are ignored for the first-order area estimate —
    documented behaviour rather than a silent failure).
    """
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if coords is None:
        raise ValueError("GeoJSON geometry has no 'coordinates'.")

    rings: List[List[Tuple[float, float]]] = []
    if gtype == "Polygon":
        rings.append([(float(x), float(y)) for x, y in coords[0]])
    elif gtype == "MultiPolygon":
        for poly in coords:
            rings.append([(float(x), float(y)) for x, y in poly[0]])
    else:
        raise ValueError(
            f"Unsupported geometry type {gtype!r}; expected Polygon or MultiPolygon."
        )
    return rings


def _planar_ring(ring: Sequence[Tuple[float, float]], lat0_rad: float
                 ) -> List[Tuple[float, float]]:
    """Project a lon/lat ring to local planar km via equirectangular projection.

    Accurate enough for field-scale (sub-km to few-km) polygons, which is the
    regime that matters for parametric agriculture, and avoids pulling in a full
    projection library.
    """
    planar = []
    for lon, lat in ring:
        x = math.radians(lon) * math.cos(lat0_rad) * _EARTH_RADIUS_KM
        y = math.radians(lat) * _EARTH_RADIUS_KM
        planar.append((x, y))
    return planar


def polygon_metrics(geometry: dict) -> Tuple[float, float, float]:
    """Return (centroid_lon, centroid_lat, area_hectares) for a GeoJSON polygon.

    Uses the shoelace formula on an equirectangular projection referenced to the
    polygon's mean latitude. Area is returned in hectares (1 km^2 = 100 ha).
    Robust to ring winding order (uses absolute area) and to unclosed rings.
    """
    rings = _iter_polygon_rings(geometry)

    # Reference latitude for the local projection = mean of all vertices.
    all_pts = [pt for ring in rings for pt in ring]
    lat0 = sum(lat for _, lat in all_pts) / len(all_pts)
    lat0_rad = math.radians(lat0)

    total_area_km2 = 0.0
    cx_km_acc = 0.0
    cy_km_acc = 0.0
    for ring in rings:
        pts = _planar_ring(ring, lat0_rad)
        # Ensure the ring is closed.
        if pts[0] != pts[-1]:
            pts = pts + [pts[0]]
        a2 = 0.0          # twice the signed area
        cx = 0.0
        cy = 0.0
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            cross = x0 * y1 - x1 * y0
            a2 += cross
            cx += (x0 + x1) * cross
            cy += (y0 + y1) * cross
        signed_area = a2 / 2.0
        if abs(signed_area) < 1e-12:
            continue
        cx /= (3.0 * a2)
        cy /= (3.0 * a2)
        total_area_km2 += abs(signed_area)
        cx_km_acc += cx * abs(signed_area)
        cy_km_acc += cy * abs(signed_area)

    if total_area_km2 <= 0.0:
        # Degenerate polygon: fall back to vertex mean.
        clon = sum(lon for lon, _ in all_pts) / len(all_pts)
        clat = lat0
        return clon, clat, 0.0

    # Area-weighted centroid back to lon/lat.
    cx_km = cx_km_acc / total_area_km2
    cy_km = cy_km_acc / total_area_km2
    centroid_lon = math.degrees(cx_km / (_EARTH_RADIUS_KM * math.cos(lat0_rad)))
    centroid_lat = math.degrees(cy_km / _EARTH_RADIUS_KM)

    area_ha = total_area_km2 * 100.0
    return centroid_lon, centroid_lat, area_ha


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km — used to quantify spatial basis risk between
    an asset centroid and the climate grid/county centroid it is priced from."""
    r1, r2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(r1) * math.cos(r2) * math.sin(dlon / 2) ** 2
    return 2 * _EARTH_RADIUS_KM * math.asin(math.sqrt(a))


# --------------------------------------------------------------------------- #
# DDL
# --------------------------------------------------------------------------- #

MIGRATION_TABLES: Dict[str, str] = {
    "schema_migrations": """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            migration_id  TEXT    PRIMARY KEY,
            applied_utc   TEXT    NOT NULL,
            description   TEXT    NOT NULL
        )
    """,
    "asset_geometries": """
        CREATE TABLE IF NOT EXISTS asset_geometries (
            asset_id            INTEGER PRIMARY KEY,
            asset_code          TEXT    NOT NULL UNIQUE,
            unit_id             INTEGER NOT NULL,      -- parent county climate panel
            crop_id             TEXT    NOT NULL,
            planting_date       TEXT,                  -- dynamic biofix (ISO date)
            geometry_geojson    TEXT    NOT NULL,      -- full GeoJSON Polygon/MultiPolygon
            centroid_lat        REAL    NOT NULL,      -- derived (pure-python)
            centroid_lon        REAL    NOT NULL,
            area_ha             REAL    NOT NULL,       -- derived polygon area
            grid_offset_km      REAL,                   -- asset centroid -> county centroid
            data_source         TEXT    NOT NULL DEFAULT 'MOCK',
            FOREIGN KEY (unit_id) REFERENCES spatial_units (unit_id)
        )
    """,
    "crop_phenology_stages": """
        CREATE TABLE IF NOT EXISTS crop_phenology_stages (
            stage_id                INTEGER PRIMARY KEY,
            crop_id                 TEXT    NOT NULL,
            stage_name              TEXT    NOT NULL,
            stage_order             INTEGER NOT NULL,
            gdd_base_c              REAL    NOT NULL,   -- base temp for GDD accrual
            gdd_upper_cap_c         REAL    NOT NULL,   -- upper developmental cap
            gdd_start               REAL    NOT NULL,   -- accumulated GDD at stage onset
            gdd_end                 REAL    NOT NULL,   -- accumulated GDD at stage end
            is_critical             INTEGER NOT NULL DEFAULT 0,  -- 1 = yield-critical
            gdd_trend_shift_per_year REAL   NOT NULL DEFAULT 0.0, -- non-stationary hook
            UNIQUE (crop_id, stage_order),
            UNIQUE (crop_id, stage_name)
        )
    """,
    "historical_claims": """
        CREATE TABLE IF NOT EXISTS historical_claims (
            claim_id            INTEGER PRIMARY KEY,
            contract_id         INTEGER,               -- nullable: pre-contract backfill
            unit_id             INTEGER NOT NULL,
            asset_id            INTEGER,               -- nullable: county-level claims
            crop_year           INTEGER NOT NULL,
            crop_id             TEXT    NOT NULL DEFAULT 'winter_wheat',
            actual_yield_t_ha   REAL    NOT NULL,      -- Y_actual (farm-level truth)
            index_yield_t_ha    REAL    NOT NULL,      -- Y_index (modelled)
            basis_error         REAL    NOT NULL,      -- epsilon = |Y_actual - Y_index|
            indemnity_paid_cad  REAL    NOT NULL DEFAULT 0.0,
            actual_loss_cad     REAL    NOT NULL DEFAULT 0.0,
            loss_ratio          REAL,                  -- indemnity / premium (if known)
            data_source         TEXT    NOT NULL DEFAULT 'MOCK',
            UNIQUE (unit_id, crop_year, crop_id, data_source),
            FOREIGN KEY (unit_id) REFERENCES spatial_units (unit_id),
            FOREIGN KEY (contract_id) REFERENCES active_contracts (contract_id),
            FOREIGN KEY (asset_id) REFERENCES asset_geometries (asset_id)
        )
    """,
}

MIGRATION_ORDER: Tuple[str, ...] = (
    "schema_migrations",
    "asset_geometries",
    "crop_phenology_stages",
    "historical_claims",
)


# --------------------------------------------------------------------------- #
# Seed reference data
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PhenologyStageSeed:
    crop_id: str
    stage_name: str
    stage_order: int
    gdd_base_c: float
    gdd_upper_cap_c: float
    gdd_start: float
    gdd_end: float
    is_critical: int
    gdd_trend_shift_per_year: float


# Winter wheat (Ontario belt) and grapevine (aligns with the engine defaults).
# GDD windows are in accumulated growing-degree-days from the crop's biofix.
PHENOLOGY_SEED: Tuple[PhenologyStageSeed, ...] = (
    # --- winter wheat: base 0 C for overwinter accrual, cap 30 C ---
    PhenologyStageSeed("winter_wheat", "emergence",      1, 0.0, 30.0,    0.0,  200.0, 0, 0.0),
    PhenologyStageSeed("winter_wheat", "tillering",      2, 0.0, 30.0,  200.0,  600.0, 0, 0.0),
    PhenologyStageSeed("winter_wheat", "stem_extension", 3, 0.0, 30.0,  600.0, 1100.0, 0, 1.2),
    PhenologyStageSeed("winter_wheat", "heading",        4, 0.0, 30.0, 1100.0, 1350.0, 1, 1.5),
    PhenologyStageSeed("winter_wheat", "flowering",      5, 0.0, 30.0, 1350.0, 1500.0, 1, 1.5),
    PhenologyStageSeed("winter_wheat", "grain_fill",     6, 0.0, 30.0, 1500.0, 1950.0, 1, 1.2),
    PhenologyStageSeed("winter_wheat", "maturity",       7, 0.0, 30.0, 1950.0, 2200.0, 0, 0.8),
    # --- grapevine (Vitis vinifera): base 10 C, cap 30 C ---
    PhenologyStageSeed("grapevine", "budbreak",  1, 10.0, 30.0,   0.0,  120.0, 0, 0.0),
    PhenologyStageSeed("grapevine", "flowering", 2, 10.0, 30.0, 300.0,  450.0, 1, 1.4),
    PhenologyStageSeed("grapevine", "veraison",  3, 10.0, 30.0, 900.0, 1100.0, 1, 1.0),
    PhenologyStageSeed("grapevine", "harvest",   4, 10.0, 30.0, 1300.0, 1600.0, 0, 0.8),
)


# --------------------------------------------------------------------------- #
# Migration engine
# --------------------------------------------------------------------------- #

def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def apply_migration(db_path: Path = DEFAULT_DB_PATH, seed: bool = True) -> Dict[str, int]:
    """Apply migration 002 to ``db_path`` idempotently. Returns row counts.

    Requires the Phase-0 tables (``spatial_units`` at minimum) to already exist so
    the foreign keys resolve.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(
            f"{db_path} not found. Run database_initializer first to build the base panel."
        )

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        if not _table_exists(conn, "spatial_units"):
            raise RuntimeError(
                "Base schema missing (spatial_units). Run database_initializer before migrating."
            )

        cur = conn.cursor()
        for table in MIGRATION_ORDER:
            cur.execute(MIGRATION_TABLES[table])
        conn.commit()

        # Record the migration (idempotent).
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (migration_id, applied_utc, description) "
            "VALUES (?, ?, ?)",
            (
                MIGRATION_ID,
                _utc_now(),
                "Add asset_geometries (GeoJSON polygons), crop_phenology_stages, historical_claims.",
            ),
        )
        conn.commit()

        if seed:
            _seed_phenology(conn)
            conn.commit()

        counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("asset_geometries", "crop_phenology_stages", "historical_claims")
        }

        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise sqlite3.IntegrityError(f"Foreign key violations: {violations}")

        LOGGER.info("Migration %s applied. Row counts: %s", MIGRATION_ID, counts)
        return counts
    finally:
        conn.close()


def _seed_phenology(conn: sqlite3.Connection) -> None:
    """Insert the phenology stage lookup (idempotent via UNIQUE + INSERT OR IGNORE)."""
    rows = [
        (
            s.crop_id, s.stage_name, s.stage_order, s.gdd_base_c, s.gdd_upper_cap_c,
            s.gdd_start, s.gdd_end, s.is_critical, s.gdd_trend_shift_per_year,
        )
        for s in PHENOLOGY_SEED
    ]
    conn.executemany(
        "INSERT OR IGNORE INTO crop_phenology_stages "
        "(crop_id, stage_name, stage_order, gdd_base_c, gdd_upper_cap_c, "
        " gdd_start, gdd_end, is_critical, gdd_trend_shift_per_year) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    LOGGER.info("Seeded %d phenology stage rows.", len(rows))


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Asset registration (used by the /v1/risk-score ingestion path)
# --------------------------------------------------------------------------- #

def register_asset(
    db_path: Path,
    asset_code: str,
    unit_id: int,
    crop_id: str,
    geometry: dict,
    planting_date: Optional[str] = None,
    data_source: str = "API",
) -> Dict[str, float]:
    """Register (or update) an insured asset from a GeoJSON polygon.

    This is the concrete server-side handler behind ``POST /v1/risk-score``:
    it derives the centroid, area and the spatial basis-risk offset to the
    parent county centroid, and persists the asset. Returns the derived metrics.
    """
    centroid_lon, centroid_lat, area_ha = polygon_metrics(geometry)

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        parent = conn.execute(
            "SELECT centroid_lat, centroid_lon FROM spatial_units WHERE unit_id = ?",
            (unit_id,),
        ).fetchone()
        if parent is None:
            raise ValueError(f"unit_id {unit_id} not present in spatial_units.")
        offset_km = haversine_km(centroid_lat, centroid_lon, parent[0], parent[1])

        conn.execute(
            """
            INSERT INTO asset_geometries
              (asset_code, unit_id, crop_id, planting_date, geometry_geojson,
               centroid_lat, centroid_lon, area_ha, grid_offset_km, data_source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(asset_code) DO UPDATE SET
              unit_id=excluded.unit_id,
              crop_id=excluded.crop_id,
              planting_date=excluded.planting_date,
              geometry_geojson=excluded.geometry_geojson,
              centroid_lat=excluded.centroid_lat,
              centroid_lon=excluded.centroid_lon,
              area_ha=excluded.area_ha,
              grid_offset_km=excluded.grid_offset_km,
              data_source=excluded.data_source
            """,
            (
                asset_code, unit_id, crop_id, planting_date, json.dumps(geometry),
                round(centroid_lat, 6), round(centroid_lon, 6), round(area_ha, 4),
                round(offset_km, 4), data_source,
            ),
        )
        conn.commit()
        LOGGER.info(
            "Registered asset %s: centroid=(%.4f, %.4f) area=%.2f ha offset=%.2f km",
            asset_code, centroid_lat, centroid_lon, area_ha, offset_km,
        )
        return {
            "centroid_lat": round(centroid_lat, 6),
            "centroid_lon": round(centroid_lon, 6),
            "area_ha": round(area_ha, 4),
            "grid_offset_km": round(offset_km, 4),
        }
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Apply FarmRisk.AI schema migration 002.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite path.")
    p.add_argument("--no-seed", action="store_true", help="Skip phenology seeding.")
    p.add_argument("--verbose", action="store_true", help="INFO-level logs.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    counts = apply_migration(db_path=args.db, seed=not args.no_seed)
    print(f"\nMigration {MIGRATION_ID} applied to {args.db}")
    for table, n in counts.items():
        print(f"  {table:<24} {n:>6} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
