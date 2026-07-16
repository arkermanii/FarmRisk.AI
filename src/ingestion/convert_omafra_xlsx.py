"""
FarmRisk.AI — Ingestion: OMAFRA Workbook → CSV Converter.

The official OMAFRA "Winter Wheat: Area and Production by County" download
(``ctywwheat.xlsx``) ships one worksheet per year (``wheat2004`` … ``wheat2024``),
each a wide county table with a multi-row banner header and regional subtotal
rows. ``omafra_parser.py`` expects a single long-format CSV. This module bridges
the two: it flattens every yearly sheet into one tidy CSV with the columns the
parser resolves —

    Year, County, Seeded Acres, Harvested Acres, Yield (bu/ac)

— dropping the regional aggregate rows (``Southern Ontario``, ``Ontario`` …) and
the trailing footnotes so only real county observations survive.

It is deliberately tolerant: the header row and the measure columns are located
by their text, not by fixed offsets, so a future re-export with shifted columns
still parses. Rows whose measures are non-numeric (suppressed ``x`` cells, notes)
are skipped with a count, never guessed.

CLI:
    python -m src.ingestion.convert_omafra_xlsx \
        --xlsx ~/Downloads/ctywwheat.xlsx \
        --out  data/omafra_winter_wheat_2004_2024.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import openpyxl

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUT_PATH = DATA_DIR / "omafra_winter_wheat_2004_2024.csv"

LOGGER = logging.getLogger("farmrisk.ingestion.convert")

# Output header — matched by omafra_parser.COLUMN_ALIASES.
OUTPUT_HEADER = ["Year", "County", "Seeded Acres", "Harvested Acres", "Yield (bu/ac)"]

# Regional rollup labels that are NOT counties and must be excluded.
AGGREGATE_LABELS = {
    "southern ontario", "western ontario", "central ontario",
    "eastern ontario", "northern ontario", "ontario",
}

# Sheets are named like 'wheat2024'; this pulls the 4-digit year out.
SHEET_YEAR_RE = re.compile(r"(\d{4})")


def _is_number(value: object) -> bool:
    """True if value is a real (non-bool) number — used to keep only data rows."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# Administrative descriptors appended to county names in some vintages
# (e.g. "Chatham-Kent Division", "Haldimand-Norfolk Regional Municipality").
_ADMIN_SUFFIX_RE = re.compile(
    r"\b(regional municipality|united counties|county|division|district|municipality)\b",
    flags=re.IGNORECASE,
)


def _clean_county(label: str) -> str:
    """Strip administrative descriptors so the County column holds the bare name.

    'Huron County' -> 'Huron'; 'Chatham-Kent Division' -> 'Chatham-Kent';
    'Haldimand-Norfolk Regional Municipality' -> 'Haldimand-Norfolk'.
    """
    s = _ADMIN_SUFFIX_RE.sub("", str(label))
    return re.sub(r"\s+", " ", s).strip(" -,")


# The planted/seeded-area column is labelled differently across vintages:
#   newer:  "Acres seeded"
#   2009-10:"Acres remaining (June 1)"
#   2004:   "June 1 area (acres)"
# All variants are matched by these tokens (the harvested column is excluded
# first so the shared word "area" never steals it).
SEEDED_TOKENS = ("seeded", "remaining", "june", "area")


def _locate_columns(header_row: Tuple[object, ...]) -> Dict[str, int]:
    """Map logical measures to column indices by scanning the header text.

    Returns indices for 'seeded', 'harvested', 'yield'. Tolerant of the three
    header vintages in the OMAFRA workbook. Raises if any is absent so a true
    layout change fails loudly instead of shifting data.
    """
    texts = {i: str(c).strip().lower() for i, c in enumerate(header_row) if c is not None}

    harvested_idx = next((i for i, t in texts.items() if "harvested" in t), None)
    yield_idx = next((i for i, t in texts.items() if "yield" in t or "bushel" in t), None)
    # Seeded/area: first area-like column that is NOT the harvested column.
    seeded_idx = next(
        (i for i, t in texts.items()
         if i != harvested_idx and any(tok in t for tok in SEEDED_TOKENS)),
        None,
    )

    idx = {"seeded": seeded_idx, "harvested": harvested_idx, "yield": yield_idx}
    missing = [k for k, v in idx.items() if v is None]
    if missing:
        raise KeyError(f"Header is missing expected measure columns {missing}: {header_row}")
    return idx


def _find_header_row(ws) -> Tuple[int, Dict[str, int]]:
    """Return (header_row_index, column_map) by finding the measures banner.

    A header row is any row mentioning 'harvested' alongside a yield/bushel
    label — common to every workbook vintage.
    """
    for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
        joined = " ".join(str(c).lower() for c in row if c is not None)
        if "harvested" in joined and ("bushel" in joined or "yield" in joined):
            return r_idx, _locate_columns(row)
    raise KeyError(f"Could not locate a header row in sheet '{ws.title}'.")


def convert_sheet(ws) -> Tuple[List[List[object]], Dict[str, int]]:
    """Flatten one yearly sheet into rows of [Year, County, seeded, harvested, yield].

    Returns the data rows plus a small stats dict (kept / skipped / aggregates).
    """
    year_match = SHEET_YEAR_RE.search(ws.title)
    if not year_match:
        LOGGER.warning("Sheet '%s' has no 4-digit year; skipped.", ws.title)
        return [], {"kept": 0, "skipped_nonnumeric": 0, "skipped_aggregate": 0}
    year = int(year_match.group(1))

    header_idx, cols = _find_header_row(ws)
    rows: List[List[object]] = []
    stats = {"kept": 0, "skipped_nonnumeric": 0, "skipped_aggregate": 0}

    for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
        if r_idx <= header_idx:
            continue
        label = row[0]
        if label is None:
            continue
        county = _clean_county(label)
        if county.lower() in AGGREGATE_LABELS:
            stats["skipped_aggregate"] += 1
            continue
        seeded = row[cols["seeded"]] if cols["seeded"] < len(row) else None
        harvested = row[cols["harvested"]] if cols["harvested"] < len(row) else None
        yld = row[cols["yield"]] if cols["yield"] < len(row) else None
        # A real county observation needs numeric seeded area and yield.
        if not (_is_number(seeded) and _is_number(yld)):
            stats["skipped_nonnumeric"] += 1
            continue
        rows.append([
            year, county,
            round(float(seeded), 2),
            round(float(harvested), 2) if _is_number(harvested) else "",
            round(float(yld), 2),
        ])
        stats["kept"] += 1
    return rows, stats


def convert_workbook(xlsx_path: Path, out_path: Path) -> Tuple[int, Path]:
    """Convert all yearly sheets in the workbook to one long CSV.

    Returns (rows_written, out_path).
    """
    xlsx_path = Path(xlsx_path)
    if not xlsx_path.exists():
        raise FileNotFoundError(f"OMAFRA workbook not found: {xlsx_path}")

    LOGGER.info("Opening workbook: %s", xlsx_path)
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)

    all_rows: List[List[object]] = []
    totals = {"kept": 0, "skipped_nonnumeric": 0, "skipped_aggregate": 0}
    for sheet_name in wb.sheetnames:
        if "wheat" not in sheet_name.lower():
            continue
        try:
            rows, stats = convert_sheet(wb[sheet_name])
        except KeyError as exc:
            # A single malformed sheet is logged and skipped, not fatal.
            LOGGER.warning("Skipping sheet '%s': %s", sheet_name, exc)
            continue
        all_rows.extend(rows)
        for k in totals:
            totals[k] += stats[k]
        LOGGER.info("  %-10s kept=%-3d aggregates_skipped=%-2d nonnumeric_skipped=%-2d",
                    sheet_name, stats["kept"], stats["skipped_aggregate"],
                    stats["skipped_nonnumeric"])
    wb.close()

    if not all_rows:
        raise RuntimeError("No data rows extracted; check the workbook layout.")

    # Sort by county then year for a tidy, diff-friendly file.
    all_rows.sort(key=lambda r: (str(r[1]), int(r[0])))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(OUTPUT_HEADER)
        writer.writerows(all_rows)

    LOGGER.info("Wrote %d rows to %s (kept=%d, aggregates=%d, nonnumeric=%d).",
                len(all_rows), out_path, totals["kept"],
                totals["skipped_aggregate"], totals["skipped_nonnumeric"])
    return len(all_rows), out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Flatten the OMAFRA county winter-wheat workbook into a long CSV."
    )
    p.add_argument("--xlsx", type=Path, required=True,
                   help="Path to ctywwheat.xlsx (the OMAFRA download).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH,
                   help=f"Output CSV path (default: {DEFAULT_OUT_PATH}).")
    p.add_argument("--quiet", action="store_true", help="Suppress INFO logs.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        n, out = convert_workbook(args.xlsx, args.out)
    except (FileNotFoundError, KeyError, RuntimeError) as exc:
        LOGGER.error("Conversion aborted: %s", exc)
        return 1
    print(f"\nConverted {n} rows -> {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
