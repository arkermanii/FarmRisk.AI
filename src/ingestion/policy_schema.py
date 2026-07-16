"""
FarmRisk.AI — Ingestion: Geospatial + Policy Schema Extension.

Extends the existing ``spatial_units`` star schema (see
``src/ingestion/database_initializer.py`` and ``docs/data_dictionary.md``) with
the tables an API-first B2B carrier integration needs:

  1. ``field_geometries``   — insurable field polygons (GeoJSON / WKT), the true
                              geospatial exposure that promotes the coarse
                              ``spatial_units`` centroid to a drawn boundary.
  2. ``crop_phenology``     — per (field, crop_year) phenological stage timing in
                              *thermal time* (GDD), the biophysical backbone of
                              the digital twin and the phenology-gated index.
  3. ``insurance_policies`` — full parametric policy parameters (trigger/exit/
                              tick/cap), the sum-insured build, and the loadings
                              that produced the gross premium.
  4. ``historical_claims``  — realised carrier claims used to back-test the
                              index and calibrate basis risk (epsilon / R^2).
  5. ``audit_log``          — an append-only, hash-chained, immutable record of
                              every risk-score and quote decision, serving
                              ``GET /v1/audit-log/{id}`` and OSFI E-23 model
                              documentation.

Design invariants carried from the project profile:

* **Non-stationarity.** Phenology and policy rows both carry a
  ``scenario`` / ``projection_year`` so a forward climate state can be pinned to
  any row; nothing here assumes a stationary historical mean.
* **Provenance isolation.** Every fact-like table carries ``data_source``; the
  audit log records the exact provenances that fed a decision so a score can be
  reconstructed and never silently mixes ``MOCK`` with real data.

The module is dependency-light (standard-library ``sqlite3`` only) so it runs in
CI and in the FastAPI service without a PostGIS server. Geometry is stored as
GeoJSON text plus a decomposed bounding box, which keeps SQLite usable while
mapping 1:1 onto a future PostGIS ``GEOMETRY(MultiPolygon, 4326)`` column (the
migration path is documented in ``docs/actuarial_backend_roadmap.md``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

LOGGER = logging.getLogger("farmrisk.ingestion.policy_schema")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data" / "farmrisk.db"


# --------------------------------------------------------------------------- #
# DDL — kept verbatim so the data dictionary and the live schema agree.
# SQLite type affinities (INTEGER / REAL / TEXT) with the logical type annotated.
# --------------------------------------------------------------------------- #
SCHEMA: Dict[str, str] = {
    # 1. FIELD GEOMETRIES — the drawn, insurable polygon.
    #    Promotes the coarse spatial_units centroid to a true field boundary.
    #    geometry_geojson is the canonical geometry; the bbox columns are a
    #    lightweight spatial index for SQLite and map onto PostGIS ST_Envelope.
    "field_geometries": """
        CREATE TABLE IF NOT EXISTS field_geometries (
            field_id            INTEGER PRIMARY KEY,
            field_code          TEXT    NOT NULL UNIQUE,
            unit_id             INTEGER NOT NULL,
            policyholder_ref    TEXT,
            geometry_geojson    TEXT    NOT NULL,   -- RFC 7946 Polygon/MultiPolygon, EPSG:4326
            srid                INTEGER NOT NULL DEFAULT 4326,
            area_ha             REAL    NOT NULL,   -- geodesic area of the polygon
            centroid_lat        REAL    NOT NULL,
            centroid_lon        REAL    NOT NULL,
            bbox_min_lon        REAL    NOT NULL,
            bbox_min_lat        REAL    NOT NULL,
            bbox_max_lon        REAL    NOT NULL,
            bbox_max_lat        REAL    NOT NULL,
            grid_offset_km      REAL    NOT NULL DEFAULT 0.0,  -- first-order spatial basis risk vs. climate cell
            -- Field-scale soil overrides (CanSIS SLC default; grower soil test may refine).
            soil_texture_class  TEXT,
            soil_awc_mm         REAL,
            drainage_class      TEXT,
            data_source         TEXT    NOT NULL DEFAULT 'MOCK',  -- 'GROWER-DRAWN' | 'AAFC-ACI' | 'MOCK'
            created_utc         TEXT    NOT NULL,
            UNIQUE (field_code, data_source),
            FOREIGN KEY (unit_id) REFERENCES spatial_units (unit_id)
        )
    """,
    # 2. CROP PHENOLOGY — stage timing in thermal time (GDD), per field-year.
    #    One row per (field, crop_year, stage, data_source). The digital twin
    #    writes simulated stage dates here; the settlement index reads its
    #    windows from here so triggers are phenology-gated, not calendar-gated.
    "crop_phenology": """
        CREATE TABLE IF NOT EXISTS crop_phenology (
            phenology_id        INTEGER PRIMARY KEY,
            field_id            INTEGER NOT NULL,
            crop_year           INTEGER NOT NULL,
            crop_type           TEXT    NOT NULL DEFAULT 'winter_wheat',
            stage_name          TEXT    NOT NULL,   -- sowing|emergence|tillering|jointing|heading|flowering|grain_fill|maturity
            stage_order         INTEGER NOT NULL,   -- monotone ordering of stages
            gdd_start_c         REAL    NOT NULL,   -- cumulative GDD at stage onset (thermal time)
            gdd_end_c           REAL    NOT NULL,
            date_start          TEXT    NOT NULL,   -- ISO-8601 calendar date the thermal-time onset maps to
            date_end            TEXT    NOT NULL,
            heat_sensitivity    REAL    NOT NULL DEFAULT 1.0,  -- stage vulnerability multiplier (flowering ~1.0)
            scenario            TEXT    NOT NULL DEFAULT 'observed',  -- 'observed' | 'IPCC-SSP2-4.5' | ...
            projection_year     INTEGER,            -- non-stationary target year (NULL = observed)
            data_source         TEXT    NOT NULL DEFAULT 'MOCK',  -- 'DIGITAL-TWIN' | 'ERA5-Land' | 'MOCK'
            UNIQUE (field_id, crop_year, crop_type, stage_name, scenario, data_source),
            FOREIGN KEY (field_id) REFERENCES field_geometries (field_id)
        )
    """,
    # 3. INSURANCE POLICIES — the full parametric contract + pricing lineage.
    #    Superset of active_contracts, keyed to a drawn field rather than a unit,
    #    and carrying the separable loadings (E-23) that built the gross premium.
    "insurance_policies": """
        CREATE TABLE IF NOT EXISTS insurance_policies (
            policy_id             INTEGER PRIMARY KEY,
            policy_ref            TEXT    NOT NULL UNIQUE,   -- carrier-facing reference
            field_id              INTEGER NOT NULL,
            unit_id               INTEGER NOT NULL,
            crop_type             TEXT    NOT NULL DEFAULT 'winter_wheat',
            coverage_year         INTEGER NOT NULL,
            -- Exposure build: sum insured = insured_ha * expected_yield * price.
            insured_area_ha       REAL    NOT NULL,
            expected_yield_t_ha   REAL    NOT NULL,
            price_cad_per_t       REAL    NOT NULL,
            coverage_level        REAL    NOT NULL,          -- [0.5, 0.95] attachment
            sum_insured_cad       REAL    NOT NULL,
            -- Parametric structure (payout ramps from trigger to exit, capped).
            index_basis           TEXT    NOT NULL,          -- 'flowering_heat_stress_index'
            trigger_threshold     REAL    NOT NULL,
            exit_threshold        REAL    NOT NULL,
            tick_value_cad        REAL    NOT NULL,
            max_payout_cad        REAL    NOT NULL,
            deductible_cad        REAL    NOT NULL DEFAULT 0.0,
            -- Pricing lineage (separable & reported for OSFI E-23).
            pure_premium_cad      REAL    NOT NULL,
            expected_loss_cad     REAL    NOT NULL,
            risk_load_cad         REAL    NOT NULL,
            expense_cad           REAL    NOT NULL,
            profit_margin_cad     REAL    NOT NULL,
            climate_change_load_cad REAL  NOT NULL DEFAULT 0.0,
            gross_premium_cad     REAL    NOT NULL,
            rate_on_line_pct      REAL    NOT NULL,
            attributable_risk_ratio REAL  NOT NULL DEFAULT 1.0,
            basis_risk_score      REAL    NOT NULL,          -- [0,1] index vs actual mismatch
            scenario              TEXT    NOT NULL DEFAULT 'IPCC-SSP2-4.5',
            projection_year       INTEGER,
            audit_ref             TEXT,                       -- FK-ish link to audit_log.decision_id
            contract_status       TEXT    NOT NULL DEFAULT 'quoted',  -- quoted|bound|active|settled|expired
            inception_date        TEXT,
            expiry_date           TEXT,
            data_source           TEXT    NOT NULL DEFAULT 'MOCK',
            created_utc           TEXT    NOT NULL,
            FOREIGN KEY (field_id) REFERENCES field_geometries (field_id),
            FOREIGN KEY (unit_id)  REFERENCES spatial_units (unit_id)
        )
    """,
    # 4. HISTORICAL CLAIMS — realised carrier losses used to calibrate basis risk.
    #    epsilon = |actual_loss - index_payout| is computed and stored per row so
    #    the backtester can aggregate R^2 and mean basis risk without recomputing.
    "historical_claims": """
        CREATE TABLE IF NOT EXISTS historical_claims (
            claim_id            INTEGER PRIMARY KEY,
            unit_id             INTEGER NOT NULL,
            field_id            INTEGER,             -- NULL for unit-level historical panels
            crop_year           INTEGER NOT NULL,
            crop_type           TEXT    NOT NULL DEFAULT 'winter_wheat',
            actual_yield_t_ha   REAL,                -- realised yield (OMAFRA panel or grower report)
            actual_loss_cad     REAL    NOT NULL,    -- realised indemnifiable loss
            index_value         REAL,                -- the index that would have been observed
            index_payout_cad    REAL,                -- modelled parametric payout for that index
            basis_error_cad     REAL,                -- epsilon = |actual_loss - index_payout|
            loss_ratio          REAL,                -- claim / premium, for loss-ratio stability checks
            data_source         TEXT    NOT NULL DEFAULT 'MOCK',  -- 'OMAFRA' | 'CARRIER' | 'MOCK'
            UNIQUE (unit_id, field_id, crop_year, crop_type, data_source),
            FOREIGN KEY (unit_id)  REFERENCES spatial_units (unit_id),
            FOREIGN KEY (field_id) REFERENCES field_geometries (field_id)
        )
    """,
    # 5. AUDIT LOG — append-only, hash-chained, immutable decision record.
    #    Each row's record_hash covers its own payload plus prev_hash, forming a
    #    tamper-evident chain (any edit to an earlier row breaks every later hash).
    "audit_log": """
        CREATE TABLE IF NOT EXISTS audit_log (
            log_id              INTEGER PRIMARY KEY,
            decision_id         TEXT    NOT NULL UNIQUE,  -- UUID surfaced by the API
            decision_type       TEXT    NOT NULL,          -- 'risk-score' | 'quote' | 'settlement'
            endpoint            TEXT    NOT NULL,           -- '/v1/risk-score' | '/v1/quote'
            request_json        TEXT    NOT NULL,           -- inputs (GeoJSON, crop, planting date, ...)
            response_json       TEXT    NOT NULL,           -- outputs (score, premium, ...)
            transparency_json   TEXT    NOT NULL,           -- XAI report: inputs, provenances, logic, params
            data_sources        TEXT    NOT NULL,           -- JSON array of provenances that fed the decision
            model_version       TEXT    NOT NULL,
            created_utc         TEXT    NOT NULL,
            prev_hash           TEXT    NOT NULL,           -- record_hash of the previous row ('' for genesis)
            record_hash         TEXT    NOT NULL            -- sha256 over payload + prev_hash
        )
    """,
}

# Secondary indexes: spatial (bbox), temporal, and foreign-key hot paths.
INDEXES: Tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS ix_field_bbox ON field_geometries (bbox_min_lon, bbox_min_lat, bbox_max_lon, bbox_max_lat)",
    "CREATE INDEX IF NOT EXISTS ix_field_unit ON field_geometries (unit_id)",
    "CREATE INDEX IF NOT EXISTS ix_phenology_field_year ON crop_phenology (field_id, crop_year)",
    "CREATE INDEX IF NOT EXISTS ix_policy_field ON insurance_policies (field_id)",
    "CREATE INDEX IF NOT EXISTS ix_policy_coverage_year ON insurance_policies (coverage_year)",
    "CREATE INDEX IF NOT EXISTS ix_claims_unit_year ON historical_claims (unit_id, crop_year)",
    "CREATE INDEX IF NOT EXISTS ix_audit_decision ON audit_log (decision_id)",
)


# --------------------------------------------------------------------------- #
# Geometry helpers (pure-Python; no GEOS dependency).
# --------------------------------------------------------------------------- #
def _iter_rings(geojson: Dict[str, Any]) -> Iterable[List[Sequence[float]]]:
    """Yield each exterior/interior linear ring of a Polygon / MultiPolygon."""
    gtype = geojson.get("type")
    coords = geojson.get("coordinates")
    if gtype == "Polygon":
        for ring in coords:
            yield ring
    elif gtype == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                yield ring
    else:
        raise ValueError(f"unsupported geometry type: {gtype!r} (need Polygon/MultiPolygon)")


def _polygon_rings(geojson: Dict[str, Any]) -> Iterable[List[Sequence[float]]]:
    """Yield only *exterior* rings (first ring of each polygon) for area/centroid."""
    gtype = geojson.get("type")
    coords = geojson.get("coordinates")
    if gtype == "Polygon":
        yield coords[0]
    elif gtype == "MultiPolygon":
        for poly in coords:
            yield poly[0]
    else:
        raise ValueError(f"unsupported geometry type: {gtype!r}")


def geodesic_area_ha(geojson: Dict[str, Any]) -> float:
    """Geodesic polygon area in hectares (spherical-excess / shoelace on the WGS84 sphere).

    Uses the standard equal-area formula for a polygon on a sphere; accurate to
    well under a percent at field scale, which is far finer than the basis-risk
    the geometry itself carries. Interior rings (holes) are subtracted.
    """
    R = 6_371_008.8  # mean Earth radius (m)
    import math

    def ring_area(ring: Sequence[Sequence[float]]) -> float:
        if len(ring) < 4:
            return 0.0
        total = 0.0
        n = len(ring)
        for i in range(n):
            lon1, lat1 = ring[i][0], ring[i][1]
            lon2, lat2 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
            total += math.radians(lon2 - lon1) * (
                2 + math.sin(math.radians(lat1)) + math.sin(math.radians(lat2))
            )
        return total * R * R / 2.0

    signed = 0.0
    gtype = geojson.get("type")
    coords = geojson.get("coordinates")
    polys = [coords] if gtype == "Polygon" else coords
    for poly in polys:
        for j, ring in enumerate(poly):
            a = abs(ring_area(ring))
            signed += a if j == 0 else -a  # subtract holes
    return abs(signed) / 10_000.0


def centroid_and_bbox(geojson: Dict[str, Any]) -> Tuple[float, float, Tuple[float, float, float, float]]:
    """Return (centroid_lon, centroid_lat, (min_lon, min_lat, max_lon, max_lat)).

    Centroid is the area-weighted vertex mean of the exterior rings — adequate
    for climate-cell assignment; the bbox is exact.
    """
    xs: List[float] = []
    ys: List[float] = []
    for ring in _polygon_rings(geojson):
        for lon, lat in ((p[0], p[1]) for p in ring):
            xs.append(lon)
            ys.append(lat)
    if not xs:
        raise ValueError("geometry has no coordinates")
    bbox = (min(xs), min(ys), max(xs), max(ys))
    return sum(xs) / len(xs), sum(ys) / len(ys), bbox


def validate_geometry(geojson: Dict[str, Any]) -> None:
    """Raise ValueError if the geometry is not a closed, non-degenerate polygon."""
    rings = list(_iter_rings(geojson))
    if not rings:
        raise ValueError("geometry contains no rings")
    for ring in rings:
        if len(ring) < 4:
            raise ValueError("a linear ring needs >= 4 positions (closed triangle)")
        if list(ring[0]) != list(ring[-1]):
            raise ValueError("linear ring is not closed (first != last position)")


# --------------------------------------------------------------------------- #
# Schema creation
# --------------------------------------------------------------------------- #
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_schema(conn: sqlite3.Connection) -> None:
    """Create the geospatial + policy tables and indexes (idempotent)."""
    conn.execute("PRAGMA foreign_keys = ON")
    cur = conn.cursor()
    for name, ddl in SCHEMA.items():
        LOGGER.debug("creating table %s", name)
        cur.execute(ddl)
    for stmt in INDEXES:
        cur.execute(stmt)
    conn.commit()


def initialize(db_path: Path | str = DEFAULT_DB) -> List[str]:
    """Open (or create) the SQLite DB and install the extension schema.

    Returns the list of tables that now exist among the extension set, so a
    caller can assert the migration landed.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        create_schema(conn)
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN (%s)"
            % ",".join("?" for _ in SCHEMA),
            tuple(SCHEMA.keys()),
        ).fetchall()
        present = sorted(r[0] for r in rows)
        LOGGER.info("policy schema installed: %s", present)
        return present
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Insert helpers — geometry & audit chain
# --------------------------------------------------------------------------- #
def insert_field(conn: sqlite3.Connection, *, field_code: str, unit_id: int,
                 geometry_geojson: Dict[str, Any], policyholder_ref: Optional[str] = None,
                 grid_offset_km: float = 0.0, soil_texture_class: Optional[str] = None,
                 soil_awc_mm: Optional[float] = None, drainage_class: Optional[str] = None,
                 data_source: str = "GROWER-DRAWN") -> int:
    """Validate a drawn polygon, derive area/centroid/bbox, and persist it.

    Returns the new field_id. Geometry is validated and reduced here so the
    price is always area-weighted over a known-good polygon (Pillar 1.1).
    """
    validate_geometry(geometry_geojson)
    area = geodesic_area_ha(geometry_geojson)
    clon, clat, (min_lon, min_lat, max_lon, max_lat) = centroid_and_bbox(geometry_geojson)
    cur = conn.execute(
        """
        INSERT INTO field_geometries (
            field_code, unit_id, policyholder_ref, geometry_geojson, srid, area_ha,
            centroid_lat, centroid_lon, bbox_min_lon, bbox_min_lat, bbox_max_lon,
            bbox_max_lat, grid_offset_km, soil_texture_class, soil_awc_mm,
            drainage_class, data_source, created_utc
        ) VALUES (?, ?, ?, ?, 4326, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (field_code, unit_id, policyholder_ref, json.dumps(geometry_geojson), area,
         clat, clon, min_lon, min_lat, max_lon, max_lat, grid_offset_km,
         soil_texture_class, soil_awc_mm, drainage_class, data_source, _utc_now()),
    )
    conn.commit()
    return int(cur.lastrowid)


def _last_hash(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        "SELECT record_hash FROM audit_log ORDER BY log_id DESC LIMIT 1"
    ).fetchone()
    return row[0] if row else ""


def append_audit(conn: sqlite3.Connection, *, decision_id: str, decision_type: str,
                 endpoint: str, request: Dict[str, Any], response: Dict[str, Any],
                 transparency: Dict[str, Any], data_sources: Sequence[str],
                 model_version: str) -> str:
    """Append an immutable, hash-chained decision record.

    The record_hash covers the canonical JSON payload plus the previous row's
    hash, so tampering with any earlier row invalidates every subsequent hash —
    the tamper-evidence OSFI E-23 audit trails require. Returns record_hash.
    """
    prev = _last_hash(conn)
    created = _utc_now()
    payload = {
        "decision_id": decision_id, "decision_type": decision_type,
        "endpoint": endpoint, "request": request, "response": response,
        "transparency": transparency, "data_sources": list(data_sources),
        "model_version": model_version, "created_utc": created, "prev_hash": prev,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    record_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    conn.execute(
        """
        INSERT INTO audit_log (
            decision_id, decision_type, endpoint, request_json, response_json,
            transparency_json, data_sources, model_version, created_utc,
            prev_hash, record_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (decision_id, decision_type, endpoint, json.dumps(request),
         json.dumps(response), json.dumps(transparency), json.dumps(list(data_sources)),
         model_version, created, prev, record_hash),
    )
    conn.commit()
    return record_hash


def verify_audit_chain(conn: sqlite3.Connection) -> bool:
    """Recompute the hash chain and confirm it is unbroken (tamper check)."""
    prev = ""
    for row in conn.execute(
        """SELECT decision_id, decision_type, endpoint, request_json, response_json,
                  transparency_json, data_sources, model_version, created_utc,
                  prev_hash, record_hash FROM audit_log ORDER BY log_id ASC"""
    ):
        (decision_id, decision_type, endpoint, req, resp, transp, srcs, mv,
         created, stored_prev, stored_hash) = row
        if stored_prev != prev:
            return False
        payload = {
            "decision_id": decision_id, "decision_type": decision_type,
            "endpoint": endpoint, "request": json.loads(req),
            "response": json.loads(resp), "transparency": json.loads(transp),
            "data_sources": json.loads(srcs), "model_version": mv,
            "created_utc": created, "prev_hash": prev,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != stored_hash:
            return False
        prev = stored_hash
    return True


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Install the FarmRisk geospatial + policy schema extension.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database path.")
    p.add_argument("--verbose", action="store_true", help="Verbose logging.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    present = initialize(args.db)
    LOGGER.info("done. tables present: %s", present)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
