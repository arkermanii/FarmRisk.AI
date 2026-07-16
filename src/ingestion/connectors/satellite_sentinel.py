"""
FarmRisk.AI — Ingestion Connector: Satellite Crop Health (Copernicus Sentinel Hub).

The third live source. It turns a field's boundary into a seasonal **vegetation
health** record derived from Sentinel-2 imagery, without the platform ever
downloading or processing a single raster: the Copernicus Sentinel Hub
*Statistical API* runs an NDVI evalscript server-side and returns per-interval
statistics (mean/min/max NDVI, valid-pixel counts). We clean those, aggregate to
seasonal features, and land them in ``remote_sensing_features`` — new predictors
that can cut basis risk beyond weather alone (a field can look fine on a weather
map yet be visibly stressed from space).

Auth: Sentinel Hub uses OAuth2 client-credentials. Create a free account at
dataspace.copernicus.eu, generate an OAuth client, and export:
    export SH_CLIENT_ID=...      SH_CLIENT_SECRET=...

Pipeline stages (each independently testable; network is injectable):
  1. ``get_oauth_token``          — client-credentials token (network).
  2. ``build_statistics_request`` — polygon + date range + NDVI evalscript.
  3. ``fetch_statistics``         — POST to the Statistical API (network).
  4. ``parse_statistics``         — response -> tidy per-interval NDVI frame.
  5. ``clean_validate``           — drop cloud/low-coverage scenes; QA report.
  6. ``aggregate_seasonal``       — per crop year: peak/mean/integrated NDVI,
                                    flowering NDVI, VCI (vegetation condition
                                    index) and an NDVI anomaly.
  7. ``ensure_table`` / ``write`` — idempotent upsert with provenance.

VCI is computed across the fetched record: VCI = 100·(NDVI−min)/(max−min). A full
Vegetation Health Index also blends a temperature condition index (TCI); the
temperature half is available from the weather connector and can be folded in
later — here we store the vegetation half (VCI) explicitly and honestly.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.weather_downscaler import CROP_WINDOWS, WINTER_WHEAT_WINDOW

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.ingestion.sentinel")

DEFAULT_BASE = "https://sh.dataspace.copernicus.eu"
TOKEN_PATH = "/auth/realms/CDSE/protocol/openid-connect/token"
STATS_PATH = "/api/v1/statistics"
PROVENANCE = "SENTINEL-HUB"

# NDVI evalscript (Sentinel-2 L2A): (B08-B04)/(B08+B04), with a data mask so the
# server reports how many valid (cloud-free) pixels backed each statistic.
NDVI_EVALSCRIPT = """//VERSION=3
function setup() {
  return {
    input: [{ bands: ["B04", "B08", "dataMask"] }],
    output: [{ id: "ndvi", bands: 1 }, { id: "dataMask", bands: 1 }]
  };
}
function evaluatePixel(s) {
  let denom = s.B08 + s.B04;
  let ndvi = denom === 0 ? 0 : (s.B08 - s.B04) / denom;
  return { ndvi: [ndvi], dataMask: [s.dataMask] };
}
"""

# Quality thresholds for a usable scene.
MIN_VALID_FRACTION = 0.5     # >= 50% of the field's pixels must be cloud-free
NDVI_RANGE = (-1.0, 1.0)


# --------------------------------------------------------------------------- #
# Config / credentials
# --------------------------------------------------------------------------- #

@dataclass
class SentinelConfig:
    client_id: str
    client_secret: str
    base_url: str = DEFAULT_BASE

    @classmethod
    def from_env(cls, env: Optional[dict] = None) -> "SentinelConfig":
        env = env if env is not None else os.environ
        cid, sec = env.get("SH_CLIENT_ID"), env.get("SH_CLIENT_SECRET")
        if not cid or not sec:
            raise RuntimeError(
                "Sentinel Hub credentials missing. Set SH_CLIENT_ID and "
                "SH_CLIENT_SECRET (free account at dataspace.copernicus.eu).")
        return cls(client_id=cid, client_secret=sec,
                   base_url=env.get("SH_BASE_URL", DEFAULT_BASE))


@dataclass
class SatelliteSpec:
    geometry: dict           # GeoJSON Polygon / MultiPolygon (WGS84)
    start_date: str          # ISO YYYY-MM-DD
    end_date: str            # ISO YYYY-MM-DD
    crop_id: str = "winter_wheat"
    aggregation_days: int = 10   # compositing interval (P10D)


# --------------------------------------------------------------------------- #
# OAuth (network)
# --------------------------------------------------------------------------- #

def get_oauth_token(
    cfg: SentinelConfig, fetch_fn: Callable[[str, bytes, dict], dict] = None
) -> str:
    """Obtain an OAuth2 client-credentials access token. Secret is never logged."""
    fetch_fn = fetch_fn or _post_form
    body = urllib.parse.urlencode({
        "grant_type": "client_credentials",
        "client_id": cfg.client_id,
        "client_secret": cfg.client_secret,
    }).encode("utf-8")
    data = fetch_fn(cfg.base_url + TOKEN_PATH, body,
                    {"Content-Type": "application/x-www-form-urlencoded"})
    token = data.get("access_token")
    if not token:
        raise RuntimeError("Sentinel Hub OAuth returned no access_token.")
    return token


def _post_form(url: str, body: bytes, headers: dict, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(url, data=body, method="POST",
                                headers={**headers, "User-Agent": "FarmRisk.AI/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Sentinel Hub HTTP {exc.code}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Sentinel Hub network error: {exc.reason}") from exc


# --------------------------------------------------------------------------- #
# Statistical API request
# --------------------------------------------------------------------------- #

def build_statistics_request(spec: SatelliteSpec) -> dict:
    """Build the Statistical API JSON body for NDVI over the field polygon."""
    return {
        "input": {
            "bounds": {
                "geometry": spec.geometry,
                "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"},
            },
            "data": [{
                "type": "sentinel-2-l2a",
                "dataFilter": {"mosaickingOrder": "leastCC"},
            }],
        },
        "aggregation": {
            "timeRange": {"from": f"{spec.start_date}T00:00:00Z",
                          "to": f"{spec.end_date}T23:59:59Z"},
            "aggregationInterval": {"of": f"P{spec.aggregation_days}D"},
            "evalscript": NDVI_EVALSCRIPT,
            "resx": 10, "resy": 10,
        },
        "calculations": {"ndvi": {"statistics": {"default": {}}}},
    }


def fetch_statistics(
    base_url: str, token: str, body: dict,
    fetch_fn: Callable[[str, bytes, dict], dict] = None,
) -> dict:
    """POST the statistics request. Sole imagery network step."""
    fetch_fn = fetch_fn or _post_json
    raw = json.dumps(body).encode("utf-8")
    return fetch_fn(base_url + STATS_PATH, raw, {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    })


def _post_json(url: str, body: bytes, headers: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(url, data=body, method="POST",
                                headers={**headers, "User-Agent": "FarmRisk.AI/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8")[:300]
        except Exception:
            pass
        raise RuntimeError(f"Sentinel Hub HTTP {exc.code}: {exc.reason} {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Sentinel Hub network error: {exc.reason}") from exc


# --------------------------------------------------------------------------- #
# Parse
# --------------------------------------------------------------------------- #

def parse_statistics(raw: dict) -> pd.DataFrame:
    """Flatten the Statistical API response into per-interval NDVI rows.

    Columns: interval_from (date), ndvi_mean, ndvi_min, ndvi_max, valid_px,
    total_px. Intervals the server flagged as errors are skipped.
    """
    data = raw.get("data")
    if data is None:
        raise ValueError("Sentinel Hub response has no 'data' block.")
    rows: List[dict] = []
    for entry in data:
        if entry.get("outputs") is None:
            continue
        interval = entry.get("interval", {})
        stats_block = entry["outputs"].get("ndvi", {}).get("bands", {}).get("B0", {})
        stats = stats_block.get("stats", {})
        if not stats:
            continue
        valid = float(stats.get("sampleCount", 0)) - float(stats.get("noDataCount", 0))
        rows.append({
            "interval_from": pd.to_datetime(interval.get("from")),
            "ndvi_mean": _num(stats.get("mean")),
            "ndvi_min": _num(stats.get("min")),
            "ndvi_max": _num(stats.get("max")),
            "valid_px": max(0.0, valid),
            "total_px": float(stats.get("sampleCount", 0)),
        })
    if not rows:
        raise RuntimeError("No NDVI intervals parsed from the Sentinel Hub response.")
    return pd.DataFrame(rows).sort_values("interval_from").reset_index(drop=True)


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# --------------------------------------------------------------------------- #
# Clean & validate
# --------------------------------------------------------------------------- #

@dataclass
class QualityReport:
    n_intervals: int
    n_kept: int
    dropped_cloudy: int
    dropped_out_of_range: int
    date_range: Tuple[str, str]

    def to_dict(self) -> dict:
        return {
            "n_intervals": self.n_intervals,
            "n_kept": self.n_kept,
            "dropped_cloudy_or_empty": self.dropped_cloudy,
            "dropped_out_of_range": self.dropped_out_of_range,
            "date_range": list(self.date_range),
        }


def clean_validate(df: pd.DataFrame) -> Tuple[pd.DataFrame, QualityReport]:
    """Drop cloud-obscured, empty and out-of-range NDVI scenes."""
    n_in = len(df)
    lo, hi = NDVI_RANGE

    valid_frac = np.where(df["total_px"] > 0, df["valid_px"] / df["total_px"], 0.0)
    cloudy = (valid_frac < MIN_VALID_FRACTION) | (df["total_px"] <= 0)
    dropped_cloudy = int(cloudy.sum())
    df = df[~cloudy].copy()

    in_range = df["ndvi_mean"].between(lo, hi) & df["ndvi_mean"].notna()
    dropped_range = int((~in_range).sum())
    df = df[in_range].copy().reset_index(drop=True)

    if len(df):
        dr = (df["interval_from"].min().strftime("%Y-%m-%d"),
              df["interval_from"].max().strftime("%Y-%m-%d"))
    else:
        dr = ("", "")
    return df, QualityReport(n_in, len(df), dropped_cloudy, dropped_range, dr)


# --------------------------------------------------------------------------- #
# Aggregate to seasonal vegetation features
# --------------------------------------------------------------------------- #

def aggregate_seasonal(df: pd.DataFrame, crop_id: str = "winter_wheat") -> pd.DataFrame:
    """Per crop year: peak/mean/min/integrated NDVI, flowering NDVI, VCI, anomaly."""
    window = CROP_WINDOWS.get(crop_id, WINTER_WHEAT_WINDOW)
    d = df.copy()
    d["doy"] = d["interval_from"].dt.dayofyear
    d["year"] = d["interval_from"].dt.year

    rows: List[dict] = []
    for year, g in d.groupby("year"):
        season = g[(g["doy"] >= window.start_doy) & (g["doy"] <= window.end_doy)]
        if season.empty:
            continue
        flower = season[(season["doy"] >= window.flower_start_doy)
                        & (season["doy"] <= window.flower_end_doy)]
        ndvi = season["ndvi_mean"].to_numpy()
        rows.append({
            "crop_year": int(year),
            "mean_growing_ndvi": round(float(np.mean(ndvi)), 4),
            "peak_ndvi": round(float(np.max(ndvi)), 4),
            "min_ndvi": round(float(np.min(ndvi)), 4),
            # Integrated NDVI ~ area under the seasonal curve (greenness x time).
            "integrated_ndvi": round(float(np.trapz(np.clip(ndvi, 0, None))), 4),
            "flowering_ndvi": round(float(flower["ndvi_mean"].mean()), 4)
                if not flower.empty else round(float(np.mean(ndvi)), 4),
            "n_valid_scenes": int(len(season)),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # VCI (vegetation condition index) across the fetched record, per the standard
    # min-max normalisation of peak NDVI.
    pk = out["peak_ndvi"]
    rng = pk.max() - pk.min()
    out["vci"] = (100.0 * (pk - pk.min()) / rng).round(1) if rng > 1e-6 else 50.0
    # NDVI anomaly vs the record mean of the growing-season NDVI.
    mg = out["mean_growing_ndvi"]
    out["ndvi_anomaly"] = (mg - mg.mean()).round(4)
    return out


# --------------------------------------------------------------------------- #
# Persist
# --------------------------------------------------------------------------- #

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS remote_sensing_features (
    feature_id         INTEGER PRIMARY KEY,
    unit_id            INTEGER NOT NULL,
    crop_year          INTEGER NOT NULL,
    crop_id            TEXT    NOT NULL DEFAULT 'winter_wheat',
    mean_growing_ndvi  REAL    NOT NULL,
    peak_ndvi          REAL    NOT NULL,
    min_ndvi           REAL    NOT NULL,
    integrated_ndvi    REAL    NOT NULL,
    flowering_ndvi     REAL    NOT NULL,
    vci                REAL    NOT NULL,
    ndvi_anomaly       REAL    NOT NULL,
    n_valid_scenes     INTEGER NOT NULL,
    data_source        TEXT    NOT NULL DEFAULT 'SENTINEL-HUB',
    UNIQUE (unit_id, crop_year, crop_id, data_source),
    FOREIGN KEY (unit_id) REFERENCES spatial_units (unit_id)
)
"""

WRITE_COLUMNS = [
    "unit_id", "crop_year", "crop_id", "mean_growing_ndvi", "peak_ndvi",
    "min_ndvi", "integrated_ndvi", "flowering_ndvi", "vci", "ndvi_anomaly",
    "n_valid_scenes", "data_source",
]


def ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(_CREATE_SQL)
    conn.commit()


def write_features(
    db_path: Path, seasonal: pd.DataFrame, unit_id: int,
    crop_id: str = "winter_wheat", source: str = PROVENANCE,
) -> int:
    """Idempotently upsert seasonal NDVI features (creates the table if needed)."""
    if seasonal.empty:
        LOGGER.warning("No NDVI features to write for unit %s.", unit_id)
        return 0
    df = seasonal.copy()
    df["unit_id"] = int(unit_id)
    df["crop_id"] = crop_id
    df["data_source"] = source
    df = df[WRITE_COLUMNS]

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        ensure_table(conn)
        if conn.execute("SELECT 1 FROM spatial_units WHERE unit_id=?", (unit_id,)).fetchone() is None:
            raise ValueError(f"unit_id {unit_id} not in spatial_units.")
        years = tuple(int(y) for y in df["crop_year"].tolist())
        ph = ",".join("?" for _ in years)
        conn.execute(
            f"DELETE FROM remote_sensing_features WHERE unit_id=? AND data_source=? "
            f"AND crop_id=? AND crop_year IN ({ph})",
            (unit_id, source, crop_id, *years),
        )
        df.to_sql("remote_sensing_features", conn, if_exists="append", index=False)
        conn.commit()
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise sqlite3.IntegrityError(f"FK violations writing NDVI: {violations}")
    finally:
        conn.close()
    LOGGER.info("Wrote %d %s NDVI feature rows for unit %s.", len(df), source, unit_id)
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
    spec: SatelliteSpec,
    unit_id: int,
    cfg: Optional[SentinelConfig] = None,
    db_path: Path = DEFAULT_DB_PATH,
    write: bool = True,
    token_fn: Callable = None,
    stats_fn: Callable = None,
) -> ConnectorResult:
    """End-to-end: token -> request -> fetch -> parse -> clean -> aggregate -> write.

    ``token_fn`` / ``stats_fn`` default to the live network calls but can be
    injected with captured responses so the pipeline runs offline in tests.
    """
    if stats_fn is None:
        cfg = cfg or SentinelConfig.from_env()
        token = get_oauth_token(cfg, fetch_fn=token_fn)
        raw = fetch_statistics(cfg.base_url, token, build_statistics_request(spec))
    else:
        # Offline / injected: stats_fn returns the statistics payload directly.
        raw = stats_fn(build_statistics_request(spec))

    parsed = parse_statistics(raw)
    cleaned, report = clean_validate(parsed)
    seasonal = aggregate_seasonal(cleaned, spec.crop_id)
    rows = write_features(db_path, seasonal, unit_id, spec.crop_id) if write else 0
    return ConnectorResult(
        unit_id=unit_id, rows_written=rows, quality=report.to_dict(),
        seasonal_years=[int(y) for y in seasonal["crop_year"].tolist()] if not seasonal.empty else [],
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Fetch Sentinel-2 NDVI crop-health features into farmrisk.db.")
    p.add_argument("--geojson", type=Path, required=True, help="File with a GeoJSON Polygon.")
    p.add_argument("--unit-id", type=int, required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--crop", default="winter_wheat")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    geometry = json.loads(Path(args.geojson).read_text(encoding="utf-8"))
    if geometry.get("type") == "Feature":
        geometry = geometry["geometry"]
    spec = SatelliteSpec(geometry=geometry, start_date=args.start,
                         end_date=args.end, crop_id=args.crop)
    res = run_connector(spec, unit_id=args.unit_id, db_path=args.db, write=not args.dry_run)
    q = res.quality
    print(f"\nSentinel Hub NDVI connector — unit {res.unit_id}")
    print(f"  scenes: kept {q['n_kept']}/{q['n_intervals']} "
          f"(dropped {q['dropped_cloudy_or_empty']} cloudy, {q['dropped_out_of_range']} out-of-range)")
    print(f"  years : {res.seasonal_years}")
    print(f"  rows written: {res.rows_written}{'  (dry run)' if args.dry_run else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
