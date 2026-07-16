"""
FarmRisk.AI — Ingestion: Historical-Claims Seeder (Phase 3e).

Populates ``historical_claims`` with the per-record basis error that the
back-test calibrates against:

    epsilon = | Y_actual - Y_index |

For every unit-year it pairs the **actual** yield (``historical_yields``) with the
**calibrated multi-factor index** (``pricing.calibration``), then derives the
parametric economics that expose basis risk:

  * ``index_yield_t_ha``  — what the parametric contract pays *on* (the index).
  * ``actual_yield_t_ha`` — the farm truth the payout is *supposed* to track.
  * ``basis_error``       — |actual - index|; the KPI.
  * ``indemnity_paid_cad``— payout triggered by the **index** shortfall (per ha).
  * ``actual_loss_cad``   — the farmer's **actual** revenue shortfall (per ha).
  * ``loss_ratio``        — indemnity / premium where a contract exists.

The gap between ``indemnity_paid`` (index-driven) and ``actual_loss``
(yield-driven) is basis risk expressed in dollars — the thing the whole platform
is built to minimise.

Idempotent: an existing seed for the same ``data_source`` is deleted and
rewritten, so re-running never duplicates rows.

CLI:
    python -m src.ingestion.claims_seeder --db data/farmrisk.db \
        --yield-source OMAFRA --climate-source ERA5-Land
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.schema_migration import apply_migration
from src.pricing.calibration import fit_index, CalibratedIndex, CalibrationResult

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.ingestion.claims")

DEFAULT_PRICE_CAD_PER_T = 285.0
DEFAULT_COVERAGE_LEVEL = 0.85


def _load_contracts(conn: sqlite3.Connection) -> Dict[int, Tuple[float, float]]:
    """Map unit_id -> (premium_cad, sum_insured_cad) for the latest contract."""
    rows = conn.execute(
        "SELECT unit_id, premium_cad, sum_insured_cad FROM active_contracts"
    ).fetchall()
    out: Dict[int, Tuple[float, float]] = {}
    for unit_id, premium, sum_insured in rows:
        out[int(unit_id)] = (float(premium), float(sum_insured))
    return out


def seed_claims(
    db_path: Path = DEFAULT_DB_PATH,
    crop_id: str = "winter_wheat",
    yield_source: str = "OMAFRA",
    climate_source: str = "ERA5-Land",
    claims_source_tag: Optional[str] = None,
    price_cad_per_t: float = DEFAULT_PRICE_CAD_PER_T,
    coverage_level: float = DEFAULT_COVERAGE_LEVEL,
) -> Tuple[int, CalibrationResult, Dict[str, float]]:
    """Seed historical_claims for one provenance pair; return (n_rows, calib, stats).

    ``claims_source_tag`` defaults to the yield source so MOCK and OMAFRA claim
    sets coexist (mirroring the multi-provenance convention elsewhere).
    """
    claims_source_tag = claims_source_tag or yield_source

    # 0. Ensure the geospatial/claims tables exist (idempotent).
    apply_migration(db_path=db_path, seed=True)

    # 1. Fit the calibrated index for this provenance pair.
    calib, index = fit_index(
        db_path=db_path, crop_id=crop_id,
        yield_source=yield_source, climate_source=climate_source,
    )

    # 2. Pull actual yields.
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        actual = pd.read_sql_query(
            "SELECT unit_id, crop_year, yield_t_ha FROM historical_yields "
            "WHERE crop_type = ? AND data_source = ? ORDER BY unit_id, crop_year",
            conn, params=(crop_id, yield_source),
        )
        contracts = _load_contracts(conn)

        rows: List[tuple] = []
        eps_list: List[float] = []
        for r in actual.itertuples():
            unit_id = int(r.unit_id)
            year = int(r.crop_year)
            y_actual = float(r.yield_t_ha)
            y_index = float(index(unit_id, year))
            eps = abs(y_actual - y_index)
            eps_list.append(eps)

            # Per-hectare parametric economics.
            potential = index.tech_potential(unit_id, year)
            guarantee = coverage_level * potential            # t/ha guarantee
            # Parametric payout fires on the INDEX shortfall; actual loss on the
            # ACTUAL shortfall. Both per hectare, in CAD.
            indemnity_per_ha = max(0.0, guarantee - y_index) * price_cad_per_t
            actual_loss_per_ha = max(0.0, guarantee - y_actual) * price_cad_per_t

            premium, sum_insured = contracts.get(unit_id, (0.0, 0.0))
            loss_ratio = (indemnity_per_ha / (premium / max(sum_insured, 1e-6))) \
                if premium > 0 and sum_insured > 0 else None

            rows.append((
                None,                       # contract_id (county-level backfill)
                unit_id,
                None,                       # asset_id
                year,
                crop_id,
                round(y_actual, 4),
                round(y_index, 4),
                round(eps, 4),
                round(indemnity_per_ha, 2),
                round(actual_loss_per_ha, 2),
                round(loss_ratio, 4) if loss_ratio is not None else None,
                claims_source_tag,
            ))

        # 3. Idempotent rewrite for this provenance.
        conn.execute("DELETE FROM historical_claims WHERE data_source = ? AND crop_id = ?",
                     (claims_source_tag, crop_id))
        conn.executemany(
            "INSERT INTO historical_claims "
            "(contract_id, unit_id, asset_id, crop_year, crop_id, actual_yield_t_ha, "
            " index_yield_t_ha, basis_error, indemnity_paid_cad, actual_loss_cad, "
            " loss_ratio, data_source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()

        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise sqlite3.IntegrityError(f"FK violations seeding claims: {violations}")
    finally:
        conn.close()

    eps_arr = np.array(eps_list, dtype="float64")
    indemnities = np.array([r[8] for r in rows], dtype="float64")
    actual_losses = np.array([r[9] for r in rows], dtype="float64")
    stats = {
        "mean_basis_error_t_ha": round(float(eps_arr.mean()), 4),
        "max_basis_error_t_ha": round(float(eps_arr.max()), 4),
        "p90_basis_error_t_ha": round(float(np.percentile(eps_arr, 90)), 4),
        "total_indemnity_per_ha_cad": round(float(indemnities.sum()), 2),
        "total_actual_loss_per_ha_cad": round(float(actual_losses.sum()), 2),
        # Dollar basis risk: how far index payouts drift from true losses.
        "payout_vs_loss_gap_per_ha_cad": round(
            float(np.abs(indemnities - actual_losses).mean()), 2),
    }
    LOGGER.info("Seeded %d claims (%s): mean epsilon=%.3f t/ha",
                len(rows), claims_source_tag, stats["mean_basis_error_t_ha"])
    return len(rows), calib, stats


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Seed historical_claims with basis error.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--crop", default="winter_wheat")
    p.add_argument("--yield-source", default="OMAFRA")
    p.add_argument("--climate-source", default="ERA5-Land")
    p.add_argument("--claims-tag", default=None, help="data_source tag (default: yield source).")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    n, calib, stats = seed_claims(
        db_path=args.db, crop_id=args.crop,
        yield_source=args.yield_source, climate_source=args.climate_source,
        claims_source_tag=args.claims_tag,
    )
    print(f"\nSeeded {n} claims  (tag: {args.claims_tag or args.yield_source})")
    print(f"  calibration detrended R^2 : {calib.r2_detrended}  (target {calib.r2_target})")
    print(f"  mean |basis error|        : {stats['mean_basis_error_t_ha']} t/ha")
    print(f"  p90 |basis error|         : {stats['p90_basis_error_t_ha']} t/ha")
    print(f"  payout-vs-loss gap        : {stats['payout_vs_loss_gap_per_ha_cad']} CAD/ha")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
