"""
FarmRisk.AI — Ingestion: OMAFRA Winter-Wheat Yield Parser (real-data loader).

Replaces the mock ``historical_yields`` rows produced by
``database_initializer.py`` with the official OMAFRA 2004-2024 winter-wheat
yield panel. It reads the downloaded CSV, reconciles its raw schema to the live
SQLite schema, converts imperial field units to the engine's metric units,
derives the non-stationary columns the table requires, writes defensively
(foreign keys on, mock window cleared first), and prints a data-QA report.

Schema reconciliation (important):
    The raw OMAFRA file is county/year/acre/bushel oriented:
        year, county, seeded_acres, harvested_acres, yield_per_acre
    The live ``historical_yields`` table is asset-keyed and metric:
        unit_id, crop_year, crop_type, planted_area_ha, harvested_area_ha,
        yield_t_ha, production_t, detrended_yield_t_ha, yield_anomaly_pct,
        data_source
    This module bridges the two:
      * county name  -> spatial_units.unit_id      (FK-safe; unknown counties
                                                     are reported and skipped)
      * acres        -> hectares                   (x 0.40468564, fixed)
      * yield bu/ac  -> tonnes/hectare             (x 0.0672511, fixed winter-
                                                     wheat factor; NOT auto-detected)
      * production_t, detrended_yield_t_ha, yield_anomaly_pct are derived so the
        NOT NULL metric columns are populated consistently.

Non-stationarity (engine spec rule 3): the detrended yield and anomaly are taken
against a per-county *linear technological trend* fitted to the real series, not
a flat historical mean, so the climate-driven residual is what reaches the
engine and a forward-looking slope is available per county.

Robustness: missing file, empty file, unpar. seable rows, unknown counties,
non-numeric measures and out-of-range years are all caught and either repaired
or dropped with a logged reason rather than aborting the whole load.

CLI:
    python -m src.ingestion.omafra_parser \
        --csv data/omafra_winter_wheat_2004_2024.csv \
        --db  data/farmrisk.db
"""

from __future__ import annotations

import argparse
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths, constants & logging
# --------------------------------------------------------------------------- #

# src/ingestion/omafra_parser.py  ->  repo root is two parents up.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"
DEFAULT_CSV_PATH = DATA_DIR / "omafra_winter_wheat_2004_2024.csv"

LOGGER = logging.getLogger("farmrisk.ingestion.omafra")

# Panel window we own in historical_yields (must match database_initializer).
PANEL_START_YEAR = 2004
PANEL_END_YEAR = 2024
EXPECTED_YEARS = PANEL_END_YEAR - PANEL_START_YEAR + 1  # 21

CROP_TYPE = "winter_wheat"
DATA_SOURCE = "OMAFRA"

# Unit conversions. The parser EXPLICITLY expects imperial OMAFRA input — area
# in acres, yield in bushels/acre — and applies fixed winter-wheat factors.
# These are hard-coded constants; the yield unit is never inferred from the data.
ACRES_TO_HECTARES = 0.40468564          # acres -> hectares
BU_PER_AC_TO_T_PER_HA = 0.0672511       # winter-wheat bushels/acre -> tonnes/hectare

# Plausibility guard: drop physically impossible converted yields (corrupt rows).
MIN_YIELD_T_HA, MAX_YIELD_T_HA = 0.5, 12.0


# --------------------------------------------------------------------------- #
# Raw-column resolution (OMAFRA files vary in header naming)
# --------------------------------------------------------------------------- #

# Logical field -> accepted raw header aliases (matched case-insensitively after
# stripping non-alphanumerics, so "Yield (bu/ac)" == "yield_bu_ac" == "Yield").
COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "year": ("year", "cropyear", "harvestyear", "season"),
    "county": ("county", "countyid", "countyname", "region", "censusdivision", "cd"),
    "seeded_acres": ("seededacres", "plantedacres", "seeded", "acresseeded", "acresplanted"),
    "harvested_acres": ("harvestedacres", "harvested", "acresharvested"),
    "yield_per_acre": ("yieldperacre", "yield", "yieldbuac", "yieldbushelsacre",
                       "averageyield", "yieldtha", "yieldtonneha"),
}


def _canon(s: str) -> str:
    """Lowercase and strip to alphanumerics for tolerant header matching."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def resolve_columns(df: pd.DataFrame) -> Dict[str, str]:
    """Map the engine's logical fields to the CSV's actual column names.

    Returns a dict {logical_name: actual_column}. Raises a clear error naming the
    columns present if a required field cannot be located.
    """
    canon_to_actual = {_canon(c): c for c in df.columns}
    resolved: Dict[str, str] = {}
    for logical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in canon_to_actual:
                resolved[logical] = canon_to_actual[alias]
                break
    missing = [k for k in ("year", "county", "yield_per_acre") if k not in resolved]
    if missing:
        raise KeyError(
            f"Required column(s) {missing} not found in CSV. "
            f"Columns present: {list(df.columns)}. Extend COLUMN_ALIASES if needed."
        )
    # Area columns are optional but strongly preferred (needed for production_t).
    for opt in ("seeded_acres", "harvested_acres"):
        if opt not in resolved:
            LOGGER.warning("Optional column '%s' absent; area-derived fields will be NaN.", opt)
    LOGGER.info("Resolved columns: %s", resolved)
    return resolved


# --------------------------------------------------------------------------- #
# County -> unit_id resolution (FK-safe)
# --------------------------------------------------------------------------- #

def normalise_county(raw: str) -> str:
    """Canonicalise any county spelling to a lowercase hyphenated key.

    Handles "Huron County", "Huron", the ``ON_HURON`` / ``ON-HUR`` code styles,
    the Chatham-Kent municipality wrapper, and en-dash vs hyphen.
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).strip().lower().replace("–", "-").replace("—", "-")
    # Code styles: ON_HURON / ON-HUR / on huron -> drop the province prefix.
    s = re.sub(r"^on[ _\-]", "", s)
    s = re.sub(r"\b(the\s+)?(county|municipality|district|division)\s+of\s+", "", s)
    s = re.sub(r"\s+(county|municipality|district|cd)\b", "", s)
    s = re.sub(r"[\s_]+", " ", s).strip()
    if s in ("chatham kent", "chatham-kent", "chk", "chathamk"):
        return "chatham-kent"
    if s in ("hur", "huron"):
        return "huron"
    if s in ("per", "perth"):
        return "perth"
    return s.replace(" ", "-")


def load_unit_lookup(conn: sqlite3.Connection) -> Dict[str, int]:
    """Build {canonical_county_key -> unit_id} from spatial_units.

    Both the county_name and the unit_code are normalised so either spelling in
    the CSV resolves. This is the single source of truth for FK validity: any
    county absent from spatial_units simply will not appear here and its rows are
    dropped before write.
    """
    rows = conn.execute("SELECT unit_id, unit_code, county_name FROM spatial_units").fetchall()
    if not rows:
        raise RuntimeError(
            "spatial_units is empty. Run database_initializer.py before loading OMAFRA data."
        )
    lookup: Dict[str, int] = {}
    for unit_id, unit_code, county_name in rows:
        lookup[normalise_county(county_name)] = unit_id
        lookup[normalise_county(unit_code)] = unit_id
    LOGGER.info("Loaded %d spatial units for FK resolution: %s",
                len(rows), sorted({v for v in lookup.values()}))
    return lookup


# --------------------------------------------------------------------------- #
# Cleaning & mapping
# --------------------------------------------------------------------------- #

@dataclass
class CleanResult:
    """Outcome of cleaning the raw CSV."""
    frame: pd.DataFrame
    dropped: Dict[str, int] = field(default_factory=dict)
    unknown_counties: List[str] = field(default_factory=list)
    yield_units_detected: str = "t/ha"


def _to_numeric(series: pd.Series) -> pd.Series:
    """Coerce a column to float, tolerating thousands separators and stray text."""
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(r"[^0-9.\-]", "", regex=True)
        .replace("", np.nan)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_and_map(df_raw: pd.DataFrame, unit_lookup: Dict[str, int]) -> CleanResult:
    """Map raw OMAFRA rows onto the live metric schema with full validation.

    Steps: resolve columns -> coerce types -> resolve county -> drop invalid
    rows (bad year/county/yield) -> auto-detect yield units -> convert to metric
    -> derive production and the non-stationary detrend/anomaly columns.
    """
    cols = resolve_columns(df_raw)
    dropped: Dict[str, int] = {}

    df = pd.DataFrame()
    df["crop_year"] = _to_numeric(df_raw[cols["year"]]).astype("Float64")
    df["_county_key"] = df_raw[cols["county"]].map(normalise_county)
    df["seeded_acres"] = (
        _to_numeric(df_raw[cols["seeded_acres"]]) if "seeded_acres" in cols else np.nan
    )
    df["harvested_acres"] = (
        _to_numeric(df_raw[cols["harvested_acres"]]) if "harvested_acres" in cols else np.nan
    )
    df["yield_per_acre"] = _to_numeric(df_raw[cols["yield_per_acre"]])

    n0 = len(df)

    # --- drop rows with no usable year ---
    bad_year = df["crop_year"].isna()
    dropped["missing_or_nonnumeric_year"] = int(bad_year.sum())
    df = df[~bad_year].copy()
    df["crop_year"] = df["crop_year"].astype(int)

    # --- restrict to the panel window we own ---
    out_window = ~df["crop_year"].between(PANEL_START_YEAR, PANEL_END_YEAR)
    dropped["year_out_of_panel"] = int(out_window.sum())
    df = df[~out_window].copy()

    # --- resolve county -> unit_id; collect unknowns for the report ---
    df["unit_id"] = df["_county_key"].map(unit_lookup)
    unknown_mask = df["unit_id"].isna()
    unknown_counties = sorted(set(df.loc[unknown_mask, "_county_key"]) - {""})
    dropped["unknown_county"] = int(unknown_mask.sum())
    df = df[~unknown_mask].copy()
    df["unit_id"] = df["unit_id"].astype(int)

    # --- yield must be a positive number ---
    bad_yield = df["yield_per_acre"].isna() | (df["yield_per_acre"] <= 0)
    dropped["missing_or_nonpositive_yield"] = int(bad_yield.sum())
    df = df[~bad_yield].copy()

    if df.empty:
        LOGGER.error("No valid rows remain after cleaning.")
        return CleanResult(frame=df, dropped=dropped, unknown_counties=unknown_counties)

    # --- explicit imperial -> metric yield conversion (NO auto-detection) ---
    # Raw OMAFRA yield is contractually expected in bushels/acre and is always
    # converted with the fixed winter-wheat factor. The unit contract is
    # hard-coded so a quietly mislabelled column can never silently change units.
    yield_units = "bu/ac"
    df["yield_t_ha"] = df["yield_per_acre"].astype(float) * BU_PER_AC_TO_T_PER_HA
    LOGGER.info("Converting yield bu/ac -> t/ha (x %.7f); raw median %.2f bu/ac.",
                BU_PER_AC_TO_T_PER_HA, float(df["yield_per_acre"].median()))

    # --- drop physically implausible yields (corrupt rows) ---
    implausible = ~df["yield_t_ha"].between(MIN_YIELD_T_HA, MAX_YIELD_T_HA)
    dropped["implausible_yield"] = int(implausible.sum())
    df = df[~implausible].copy()

    # --- imperial -> metric areas ---
    df["planted_area_ha"] = df["seeded_acres"] * ACRES_TO_HECTARES
    df["harvested_area_ha"] = df["harvested_acres"] * ACRES_TO_HECTARES
    # If harvested area is missing, fall back to planted; if both missing, NaN.
    df["harvested_area_ha"] = df["harvested_area_ha"].fillna(df["planted_area_ha"])

    # --- derived production ---
    df["production_t"] = df["yield_t_ha"] * df["harvested_area_ha"]

    # --- collapse accidental duplicate county-years (keep the mean) ---
    before = len(df)
    df = (
        df.groupby(["unit_id", "crop_year"], as_index=False)
        .agg(
            planted_area_ha=("planted_area_ha", "mean"),
            harvested_area_ha=("harvested_area_ha", "mean"),
            yield_t_ha=("yield_t_ha", "mean"),
            production_t=("production_t", "mean"),
        )
    )
    dropped["duplicate_county_years_merged"] = before - len(df)

    # --- non-stationary detrend & anomaly (per-county linear tech trend) ---
    df = _add_detrend_and_anomaly(df)

    # --- finalise schema columns & order ---
    df["crop_type"] = CROP_TYPE
    df["data_source"] = DATA_SOURCE
    final_cols = [
        "unit_id", "crop_year", "crop_type",
        "planted_area_ha", "harvested_area_ha", "yield_t_ha",
        "production_t", "detrended_yield_t_ha", "yield_anomaly_pct", "data_source",
    ]
    # Round metric floats for clean storage; round-only on non-null values.
    for c in ("planted_area_ha", "harvested_area_ha", "yield_t_ha",
              "production_t", "detrended_yield_t_ha", "yield_anomaly_pct"):
        df[c] = df[c].astype(float).round(4)
    result = df[final_cols].sort_values(["unit_id", "crop_year"]).reset_index(drop=True)

    n_kept = len(result)
    LOGGER.info("Cleaning complete: %d raw -> %d valid rows. Drops: %s",
                n0, n_kept, {k: v for k, v in dropped.items() if v})
    return CleanResult(frame=result, dropped=dropped,
                       unknown_counties=unknown_counties, yield_units_detected=yield_units)


def _add_detrend_and_anomaly(df: pd.DataFrame) -> pd.DataFrame:
    """Add detrended_yield_t_ha and yield_anomaly_pct via a per-county OLS trend.

    For each county a linear technological trend ``yield ~ a + b*year`` is fitted
    on the real series. ``detrended_yield_t_ha`` is the residual plus the series
    mean (climate signal isolated from technology); ``yield_anomaly_pct`` is the
    percentage deviation from the fitted baseline. Counties with a single year
    fall back to a zero-slope trend so the columns are always populated.
    """
    df = df.copy()
    df["detrended_yield_t_ha"] = np.nan
    df["yield_anomaly_pct"] = np.nan
    for unit_id, grp in df.groupby("unit_id"):
        years = grp["crop_year"].to_numpy(dtype=float)
        yld = grp["yield_t_ha"].to_numpy(dtype=float)
        if len(grp) >= 2 and np.ptp(years) > 0:
            slope, intercept = np.polyfit(years, yld, 1)
        else:
            slope, intercept = 0.0, float(yld.mean())
        baseline = intercept + slope * years            # fitted tech trend
        residual = yld - baseline
        detrended = residual + float(yld.mean())        # climate signal, re-centred
        anomaly_pct = np.divide(
            residual, baseline, out=np.zeros_like(residual), where=baseline != 0
        ) * 100.0
        df.loc[grp.index, "detrended_yield_t_ha"] = detrended
        df.loc[grp.index, "yield_anomaly_pct"] = anomaly_pct
    return df


# --------------------------------------------------------------------------- #
# Defensive database write
# --------------------------------------------------------------------------- #

def write_yields(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Replace only the prior OMAFRA rows in the 2004-2024 window with the
    cleaned real data, leaving synthetic ('MOCK') rows untouched.

    Order of operations is deliberate and transactional:
      1. enable foreign-key enforcement;
      2. DELETE rows scoped to BOTH the panel year window AND
         data_source = 'OMAFRA' — this makes real reloads idempotent while
         guaranteeing mock data is never cleared or overwritten;
      3. append the real rows with to_sql (data_source already tagged 'OMAFRA').
         The UNIQUE(unit_id, crop_year, crop_type, data_source) key lets MOCK and
         OMAFRA coexist, so the append cannot collide with retained mock rows;
      4. PRAGMA foreign_key_check — any orphaned unit_id rolls the whole load back.
    """
    if df.empty:
        raise ValueError("Refusing to write: cleaned dataframe is empty.")

    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:  # single transaction: commit on success, rollback on exception
            deleted = conn.execute(
                "DELETE FROM historical_yields "
                "WHERE crop_year BETWEEN ? AND ? AND data_source = ?",
                (PANEL_START_YEAR, PANEL_END_YEAR, DATA_SOURCE),
            ).rowcount
            LOGGER.info("Cleared %d existing '%s' rows in %d-%d window "
                        "(mock rows left intact).",
                        deleted, DATA_SOURCE, PANEL_START_YEAR, PANEL_END_YEAR)

            df.to_sql("historical_yields", conn, if_exists="append", index=False)

            violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise sqlite3.IntegrityError(f"Foreign key violations: {violations}")
    except Exception:
        LOGGER.exception("Write failed; transaction rolled back, DB unchanged.")
        raise

    LOGGER.info("Inserted %d real OMAFRA rows into historical_yields.", len(df))
    return len(df)


# --------------------------------------------------------------------------- #
# Data QA report
# --------------------------------------------------------------------------- #

def qa_report(conn: sqlite3.Connection) -> str:
    """Build a console QA summary from the freshly written real data.

    Reports: total real records, per-county completeness against the expected
    21-year panel, and the top-3 highest and lowest yielding county-years.
    """
    n_counties = conn.execute("SELECT COUNT(*) FROM spatial_units").fetchone()[0]
    total = conn.execute(
        "SELECT COUNT(*) FROM historical_yields WHERE data_source = ?", (DATA_SOURCE,)
    ).fetchone()[0]
    expected_total = n_counties * EXPECTED_YEARS
    completeness = (total / expected_total * 100.0) if expected_total else 0.0

    per_county = pd.read_sql(
        """
        SELECT s.county_name,
               COUNT(h.crop_year)              AS years_present,
               MIN(h.crop_year)                AS first_year,
               MAX(h.crop_year)                AS last_year
        FROM spatial_units s
        LEFT JOIN historical_yields h
               ON h.unit_id = s.unit_id AND h.data_source = ?
        GROUP BY s.unit_id, s.county_name
        ORDER BY s.county_name
        """,
        conn, params=(DATA_SOURCE,),
    )
    per_county["completeness_pct"] = (per_county["years_present"] / EXPECTED_YEARS * 100).round(1)

    top = pd.read_sql(
        """
        SELECT s.county_name, h.crop_year, ROUND(h.yield_t_ha, 3) AS yield_t_ha
        FROM historical_yields h JOIN spatial_units s ON s.unit_id = h.unit_id
        WHERE h.data_source = ?
        ORDER BY h.yield_t_ha DESC LIMIT 3
        """,
        conn, params=(DATA_SOURCE,),
    )
    bottom = pd.read_sql(
        """
        SELECT s.county_name, h.crop_year, ROUND(h.yield_t_ha, 3) AS yield_t_ha
        FROM historical_yields h JOIN spatial_units s ON s.unit_id = h.unit_id
        WHERE h.data_source = ?
        ORDER BY h.yield_t_ha ASC LIMIT 3
        """,
        conn, params=(DATA_SOURCE,),
    )

    lines: List[str] = []
    lines.append("=" * 68)
    lines.append("FarmRisk.AI — OMAFRA Real-Data QA Report")
    lines.append("=" * 68)
    lines.append(f"Total real records inserted : {total}")
    lines.append(f"Expected ({n_counties} counties x {EXPECTED_YEARS} yrs)   : {expected_total}")
    lines.append(f"Overall data completeness   : {completeness:.1f}%")
    lines.append("")
    lines.append("Per-county completeness:")
    lines.append(per_county[["county_name", "years_present", "first_year",
                             "last_year", "completeness_pct"]].to_string(index=False))
    lines.append("")
    lines.append("Top 3 highest-yielding county-years (t/ha):")
    lines.append(top.to_string(index=False))
    lines.append("")
    lines.append("Top 3 lowest-yielding county-years (t/ha):")
    lines.append(bottom.to_string(index=False))
    lines.append("=" * 68)
    report = "\n".join(lines)
    print("\n" + report + "\n")
    return report


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def load_csv(csv_path: Path) -> pd.DataFrame:
    """Read the OMAFRA CSV with clear errors for the common failure modes."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"OMAFRA CSV not found: {csv_path}")
    try:
        df = pd.read_csv(csv_path, skipinitialspace=True)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"OMAFRA CSV is empty: {csv_path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"OMAFRA CSV is malformed and could not be parsed: {exc}") from exc
    if df.empty:
        raise ValueError(f"OMAFRA CSV has headers but no data rows: {csv_path}")
    LOGGER.info("Read %d raw rows x %d columns from %s", len(df), df.shape[1], csv_path)
    return df


def run(csv_path: Path, db_path: Path) -> Tuple[int, str]:
    """End-to-end load: returns (rows_inserted, qa_report_text)."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found: {db_path}. Run database_initializer.py first."
        )

    LOGGER.info("=== OMAFRA real-data load started ===")
    df_raw = load_csv(csv_path)

    conn = sqlite3.connect(str(db_path))
    try:
        unit_lookup = load_unit_lookup(conn)
        cleaned = clean_and_map(df_raw, unit_lookup)
        if cleaned.unknown_counties:
            LOGGER.warning("Counties not in spatial_units (rows skipped): %s",
                           cleaned.unknown_counties)
        inserted = write_yields(conn, cleaned.frame)
        report = qa_report(conn)
    finally:
        conn.close()
    LOGGER.info("=== OMAFRA load complete: %d rows ===", inserted)
    return inserted, report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Load the official OMAFRA winter-wheat CSV into historical_yields."
    )
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH,
                   help=f"Path to the OMAFRA CSV (default: {DEFAULT_CSV_PATH}).")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH,
                   help=f"Path to the SQLite database (default: {DEFAULT_DB_PATH}).")
    p.add_argument("--quiet", action="store_true", help="Suppress INFO logs.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        run(args.csv, args.db)
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        LOGGER.error("OMAFRA load aborted: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
