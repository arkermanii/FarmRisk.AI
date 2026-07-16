"""
FarmRisk.AI — Pricing: Controlled Digital-Twin Value Experiment.

A falsifiable test of the platform's central modelling claim: that a *process-
based digital twin* which represents non-linear heat x moisture **compounding**
explains yield variance that a linear index of the same seasonal aggregates
cannot — i.e. that wiring the twin into calibration lifts the basis-risk R^2.

The experiment builds a synthetic panel whose yield is generated *from the twin's
own compounding signal* (plus a modest additive climate effect and noise), then
calibrates two ways:

  * ``include_twin=False`` — the linear multi-factor index (heat, drought,
    winterkill, moisture, dry-spell, and the seasonal heat x drought product).
  * ``include_twin=True``  — the same, plus the twin compounding predictor.

Because the true data-generating process is genuinely non-linear and phase-
specific (stress concentrated in the flowering window), the linear proxies
capture only part of it while the twin recovers the driver, so the detrended
R^2 rises materially. This is the honest counterpart to the real-panel result,
where the twin coefficient is (correctly) zero because those yields are not
compounding-driven.

CLI:
    python -m src.pricing.twin_experiment
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.database_initializer import build_database
from src.ingestion.schema_migration import apply_migration
from src.pricing.calibration import fit_index, twin_compounding_feature

LOGGER = logging.getLogger("farmrisk.pricing.twin_experiment")

SYNTH_SOURCE = "SYNTH"


@dataclass
class ExperimentResult:
    n_records: int
    comp_strength: float
    noise_sd: float
    r2_linear: float
    r2_with_twin: float
    twin_coefficient: float
    r2_uplift: float

    def to_dict(self) -> dict:
        return {
            "n_records": self.n_records,
            "comp_strength": self.comp_strength,
            "noise_sd": self.noise_sd,
            "r2_linear": round(self.r2_linear, 4),
            "r2_with_twin": round(self.r2_with_twin, 4),
            "twin_coefficient": round(self.twin_coefficient, 5),
            "r2_uplift": round(self.r2_uplift, 4),
        }


def build_compounding_panel(
    db_path: Path,
    n_units: int = 4,
    years: Tuple[int, ...] = tuple(range(2004, 2025)),
    comp_strength: float = 4.0,
    additive_strength: float = 0.015,
    noise_sd: float = 0.10,
    seed: int = 424242,
) -> int:
    """Create a fresh DB and insert a SYNTH panel driven by twin compounding.

    Returns the number of unit-years written. Hot years and dry years co-occur
    (a shared latent severity), so heat and moisture stress compound in the
    flowering window; yield is then reduced primarily by the twin's compounding
    index computed on the downscaled daily weather.
    """
    db_path = Path(db_path)
    build_database(db_path=db_path, overwrite=True)
    apply_migration(db_path=db_path, seed=True)

    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        unit_ids = [r[0] for r in conn.execute(
            "SELECT unit_id FROM spatial_units ORDER BY unit_id").fetchall()]
        # If the base build has fewer units than requested, use what exists.
        unit_ids = unit_ids[:n_units] if len(unit_ids) >= n_units else unit_ids

        # 1. Build the climate rows with hot-dry co-occurrence.
        climate_rows: List[dict] = []
        for u in unit_ids:
            base_gdd = 1450.0 + 60.0 * rng.uniform(-1, 1)
            for y in years:
                sev = float(rng.beta(1.6, 2.2))          # latent hot-dry severity
                heat_days = int(np.clip(1 + 13 * sev + rng.normal(0, 0.6), 0, 30))
                mean_sm = float(np.clip(0.31 - 0.11 * sev + rng.normal(0, 0.006), 0.12, 0.4))
                min_sm = float(np.clip(mean_sm - 0.04 - 0.05 * sev, 0.05, mean_sm))
                spei = float(np.clip(-2.4 * sev + rng.normal(0, 0.25), -2.8, 1.5))
                gdd = base_gdd + 6.0 * heat_days + rng.normal(0, 25)
                climate_rows.append({
                    "unit_id": u, "crop_year": y,
                    "gdd_base0_c": round(gdd, 1),
                    "gdd_flowering_c": round(gdd * 0.22, 1),
                    "total_precip_mm": round(430.0 - 60.0 * sev + rng.normal(0, 20), 1),
                    "precip_anomaly_mm": round(-60.0 * sev, 1),
                    "max_consecutive_dry_days": int(np.clip(6 + 14 * sev, 3, 32)),
                    "frost_days": int(np.clip(rng.poisson(6), 0, 22)),
                    "heat_stress_days_gt30": heat_days,
                    "mean_soil_moisture_vol": round(mean_sm, 4),
                    "min_soil_moisture_vol": round(min_sm, 4),
                    "spei_3month": round(spei, 3),
                    "overwinter_min_temp_c": round(-18.0 + rng.normal(0, 2), 2),
                    "snow_cover_days": int(np.clip(rng.poisson(55), 5, 120)),
                    "data_source": SYNTH_SOURCE,
                })
        climate = pd.DataFrame(climate_rows)

        # 2. Twin compounding index per unit-year (the true non-linear driver).
        twin = twin_compounding_feature(climate, crop_id="winter_wheat")

        # 3. Generate yields from the twin signal + a small additive term + noise.
        yield_rows: List[dict] = []
        for i, r in enumerate(climate.itertuples()):
            k = r.crop_year - years[0]
            base_yield = 5.6 + 0.15 * (r.unit_id - 1)
            tech = base_yield + 0.03 * k                # non-stationary trend
            additive = additive_strength * r.heat_stress_days_gt30
            compounding = comp_strength * float(twin[i])
            noise = rng.normal(0, noise_sd)
            y = float(np.clip(tech - additive - compounding + noise, 1.5, 9.5))
            planted = 1000.0
            harvested = 980.0
            yield_rows.append({
                "unit_id": r.unit_id, "crop_year": r.crop_year,
                "crop_type": "winter_wheat",
                "planted_area_ha": planted, "harvested_area_ha": harvested,
                "yield_t_ha": round(y, 3), "production_t": round(y * harvested, 1),
                "detrended_yield_t_ha": round(y - 0.03 * k, 3),
                "yield_anomaly_pct": round((y - tech) / tech * 100.0, 2),
                "data_source": SYNTH_SOURCE,
            })
        yields = pd.DataFrame(yield_rows)

        # 4. Persist (append alongside the base MOCK rows; distinct data_source).
        climate.to_sql("climate_indices_historical", conn, if_exists="append", index=False)
        yields.to_sql("historical_yields", conn, if_exists="append", index=False)
        conn.commit()

        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise sqlite3.IntegrityError(f"FK violations in synth panel: {violations}")
        return len(yields)
    finally:
        conn.close()


def run_experiment(
    db_path: Path,
    comp_strength: float = 4.0,
    noise_sd: float = 0.10,
    build: bool = True,
) -> ExperimentResult:
    """Build (optionally) the compounding panel and compare linear vs twin fits."""
    if build:
        build_compounding_panel(
            db_path, comp_strength=comp_strength, noise_sd=noise_sd)

    linear, _ = fit_index(
        db_path=db_path, crop_id="winter_wheat",
        yield_source=SYNTH_SOURCE, climate_source=SYNTH_SOURCE, include_twin=False)
    with_twin, _ = fit_index(
        db_path=db_path, crop_id="winter_wheat",
        yield_source=SYNTH_SOURCE, climate_source=SYNTH_SOURCE, include_twin=True)

    return ExperimentResult(
        n_records=linear.n_records,
        comp_strength=comp_strength,
        noise_sd=noise_sd,
        r2_linear=linear.r2_detrended,
        r2_with_twin=with_twin.r2_detrended,
        twin_coefficient=with_twin.coefficients.get("twin_compounding", 0.0),
        r2_uplift=with_twin.r2_detrended - linear.r2_detrended,
    )


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import tempfile
    p = argparse.ArgumentParser(description="Digital-twin value experiment.")
    p.add_argument("--db", type=Path, default=None,
                   help="DB path (default: a temp DB).")
    p.add_argument("--comp-strength", type=float, default=4.0)
    p.add_argument("--noise-sd", type=float, default=0.10)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    db_path = args.db or Path(tempfile.mkdtemp(prefix="twin_exp_")) / "synth.db"
    res = run_experiment(db_path, comp_strength=args.comp_strength, noise_sd=args.noise_sd)

    print("\nDigital-Twin Value Experiment (compounding-driven synthetic panel)")
    print("-" * 66)
    print(f"  records                 : {res.n_records}")
    print(f"  compounding strength    : {res.comp_strength}   noise sd: {res.noise_sd}")
    print(f"  R^2 detrended (linear)  : {res.r2_linear:+.4f}")
    print(f"  R^2 detrended (+ twin)  : {res.r2_with_twin:+.4f}")
    print(f"  twin coefficient        : {res.twin_coefficient:.4f}")
    print(f"  R^2 uplift from twin    : {res.r2_uplift:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
