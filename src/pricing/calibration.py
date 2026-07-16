"""
FarmRisk.AI — Pricing: Multi-Factor Index Calibration (Phase 3d).

The single-driver proxy index in ``backtest.py`` was deliberately weak — it
exists to be *failed* by the back-test. This module fits the real, production
index: a multi-predictor climate damage model calibrated against actual yields,
whose job is to push the detrended R^2 toward the spec's 0.8 basis-risk target.

Model
-----
For unit *i* and year *t*:

    Y_index[i,t] = TechPotential[i,t]  -  sum_k  beta_k * D_k[i,t]

where ``TechPotential`` is the unit's forward-projected technology trend (the
non-stationary baseline — a per-unit intercept plus a shared technology slope),
and ``D_k`` are physically-motivated climate **damage predictors**:

  * flowering heat-stress days (>30 C),
  * drought severity  = max(0, -SPEI_3month),
  * winterkill        = max(0, -(overwinter_min_temp_c + 17)),   [winter wheat]
  * moisture deficit  = max(0, moisture_ref - min_soil_moisture_vol),
  * dry-spell length  = max_consecutive_dry_days.

Coefficients are fitted by least squares on the **within-unit detrended** panel
(each unit's yield and predictors are centred on their own trend), so a spurious
R^2 from a shared upward time march is removed before fitting — the same
non-stationarity safeguard the back-test uses, applied at calibration time.

The fitted object is an :class:`CalibratedIndex`, a drop-in ``IndexProvider`` for
``backtest.run_backtest`` and for seeding ``historical_claims``.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.pricing.backtest import detrend, ols_trend, r_squared, R2_TARGET
from src.ingestion.weather_downscaler import downscale_season, CROP_WINDOWS
from src.engine.biological_engine import (
    AggregationParameters,
    CompoundingStressCalculator,
    StressParameters,
    YieldLossExporter,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.pricing.calibration")

# Winter-wheat winterkill reference: damage accrues below -17 C over-winter min.
WINTERKILL_REF_C = -17.0


@dataclass
class PredictorSpec:
    """One climate damage predictor and how it is derived from a climate row."""
    name: str
    # A vectorised function mapping the climate DataFrame to a predictor series.
    builder: Callable[[pd.DataFrame], np.ndarray]


def _heat(df: pd.DataFrame) -> np.ndarray:
    return df["heat_stress_days_gt30"].to_numpy(dtype="float64")


def _drought(df: pd.DataFrame) -> np.ndarray:
    return np.maximum(0.0, -df["spei_3month"].to_numpy(dtype="float64"))


def default_predictors(moisture_ref: float = 0.24) -> List[PredictorSpec]:
    """The production predictor set for winter wheat (all yield-reducing).

    Includes a **heat x drought compounding** term: the biological thesis of the
    engine is that simultaneous heat and moisture stress damage yield far more
    than the sum of the parts, so the index carries an explicit interaction
    predictor rather than assuming additive damage.
    """
    return [
        PredictorSpec("heat_stress_days", _heat),
        PredictorSpec("drought_spei", _drought),
        PredictorSpec("winterkill",
                      lambda df: np.maximum(
                          0.0, -(df["overwinter_min_temp_c"].to_numpy(dtype="float64")
                                 - WINTERKILL_REF_C))),
        PredictorSpec("moisture_deficit",
                      lambda df: np.maximum(
                          0.0, moisture_ref - df["min_soil_moisture_vol"].to_numpy(dtype="float64"))),
        PredictorSpec("dry_spell",
                      lambda df: df["max_consecutive_dry_days"].to_numpy(dtype="float64")),
        PredictorSpec("heat_x_drought", lambda df: _heat(df) * _drought(df)),
    ]


def twin_compounding_feature(
    df: pd.DataFrame, crop_id: str = "winter_wheat"
) -> np.ndarray:
    """Per unit-year biophysical compounding-stress index from the digital twin.

    For each row we temporally downscale the seasonal climate to a daily series,
    then run the twin's non-linear heat x moisture compounding over the flowering
    window and return the season biological damage fraction Y_loss in [0, 1].
    This is the twin's *unique* contribution — a joint-stress signal a linear
    additive index of the same aggregates cannot represent.
    """
    calc = CompoundingStressCalculator(StressParameters())
    exporter = YieldLossExporter(AggregationParameters())
    window = CROP_WINDOWS.get(crop_id, CROP_WINDOWS["winter_wheat"])
    out = np.zeros(len(df), dtype="float64")

    for i, r in enumerate(df.itertuples()):
        row = {
            "gdd_base0_c": getattr(r, "gdd_base0_c", None),
            "heat_stress_days_gt30": getattr(r, "heat_stress_days_gt30", 0),
            "mean_soil_moisture_vol": getattr(r, "mean_soil_moisture_vol", 0.28),
            "min_soil_moisture_vol": getattr(r, "min_soil_moisture_vol", 0.22),
        }
        dates, temps, soil = downscale_season(
            row, crop_id, int(r.unit_id), int(r.crop_year)
        )
        doy = dates.dayofyear.to_numpy()
        fmask = (doy >= window.flower_start_doy) & (doy <= window.flower_end_doy)
        temp_stats = {
            "p95": float(np.percentile(temps, 95)), "max": float(temps.max()),
            "std": float(temps.std()),
        }
        moist_stats = {
            "mean": float(soil.mean()), "std": float(soil.std()),
            "p05": float(np.percentile(soil, 5)), "min": float(soil.min()),
        }
        thresholds = calc.resolve_thresholds(temp_stats, moist_stats)
        comp = calc.daily_penalty(temps, soil, fmask, thresholds)
        out[i] = exporter.season_yield_loss(comp["penalty"], fmask)
    return out


def twin_predictor(crop_id: str = "winter_wheat") -> PredictorSpec:
    """A PredictorSpec that injects the digital-twin compounding index."""
    return PredictorSpec("twin_compounding",
                         lambda df: twin_compounding_feature(df, crop_id))


@dataclass
class CalibrationResult:
    crop_id: str
    yield_source: str
    climate_source: str
    n_records: int
    n_units: int
    predictors: List[str]
    coefficients: Dict[str, float]        # damage coefficient per predictor
    tech_slope_t_ha_per_year: float
    unit_intercepts: Dict[int, float]
    r2_raw: float
    r2_detrended: float
    r2_target: float
    meets_r2_target: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["unit_intercepts"] = {int(k): round(v, 4) for k, v in self.unit_intercepts.items()}
        return d


class CalibratedIndex:
    """A fitted index; callable as ``index(unit_id, crop_year) -> Y_index (t/ha)``."""

    def __init__(
        self,
        crop_id: str,
        predictors: List[PredictorSpec],
        coefficients: np.ndarray,
        unit_trend: Dict[int, Tuple[float, float]],   # unit_id -> (slope, intercept)
        climate_lookup: Dict[Tuple[int, int], Dict[str, float]],
    ) -> None:
        self.crop_id = crop_id
        self.predictors = predictors
        self.coefficients = coefficients
        self.unit_trend = unit_trend
        self.climate_lookup = climate_lookup

    def tech_potential(self, unit_id: int, crop_year: int) -> float:
        """Non-stationary technology baseline for a unit-year (per-unit trend)."""
        trend = self.unit_trend.get(int(unit_id))
        if trend is None:
            slopes = [s for s, _ in self.unit_trend.values()]
            intercepts = [b for _, b in self.unit_trend.values()]
            slope, intercept = float(np.mean(slopes)), float(np.mean(intercepts))
        else:
            slope, intercept = trend
        return intercept + slope * crop_year

    def __call__(self, unit_id: int, crop_year: int) -> float:
        key = (int(unit_id), int(crop_year))
        clim = self.climate_lookup.get(key)
        potential = self.tech_potential(unit_id, crop_year)
        if clim is None:
            return float(potential)          # no climate row -> baseline only
        damage = 0.0
        for spec, beta in zip(self.predictors, self.coefficients):
            damage += beta * clim[spec.name]
        return float(potential - damage)


# --------------------------------------------------------------------------- #
# Fit
# --------------------------------------------------------------------------- #

def _nonneg_lstsq(
    X: np.ndarray, y: np.ndarray, warm_start: np.ndarray, iters: int = 500
) -> np.ndarray:
    """Non-negative least squares by projected gradient descent.

    Minimises ||X beta - y||^2 subject to beta >= 0. A projected-gradient loop
    keeps the module dependency-free (SciPy's ``nnls`` is not assumed available)
    while giving a principled non-negative damage fit rather than a naive clip.
    """
    beta = np.maximum(warm_start, 0.0).astype("float64")
    # Lipschitz step from the largest eigenvalue of X^T X (power-free bound).
    gram = X.T @ X
    step = 1.0 / (np.linalg.norm(gram, ord=2) + 1e-9)
    Xty = X.T @ y
    for _ in range(iters):
        grad = gram @ beta - Xty
        beta = np.maximum(0.0, beta - step * grad)
    return beta


def _load_calibration_panel(
    db_path: Path, crop_id: str, yield_source: str, climate_source: str
) -> pd.DataFrame:
    conn = sqlite3.connect(str(db_path))
    try:
        yields = pd.read_sql_query(
            "SELECT unit_id, crop_year, yield_t_ha FROM historical_yields "
            "WHERE crop_type = ? AND data_source = ?",
            conn, params=(crop_id, yield_source),
        )
        climate = pd.read_sql_query(
            "SELECT unit_id, crop_year, heat_stress_days_gt30, spei_3month, "
            "overwinter_min_temp_c, min_soil_moisture_vol, max_consecutive_dry_days, "
            "gdd_base0_c, mean_soil_moisture_vol "
            "FROM climate_indices_historical WHERE data_source = ?",
            conn, params=(climate_source,),
        )
    finally:
        conn.close()
    panel = yields.merge(climate, on=["unit_id", "crop_year"], how="inner")
    if panel.empty:
        raise RuntimeError(
            f"No joinable rows for yields={yield_source!r} x climate={climate_source!r}. "
            "Check provenance tags."
        )
    return panel.sort_values(["unit_id", "crop_year"]).reset_index(drop=True)


def _attach_ndvi(panel: pd.DataFrame, db_path: Path, crop_id: str) -> pd.DataFrame:
    """Left-join satellite NDVI anomaly onto the panel; fill absent rows with 0.

    Missing satellite coverage (no ``remote_sensing_features`` table, or no row
    for a unit-year) is neutral, not fatal: the ``ndvi_anomaly`` is set to 0 so
    the derived shortfall predictor contributes nothing there rather than
    dropping the row. This lets calibration run whether or not the satellite
    connector has been used.
    """
    panel = panel.copy()
    conn = sqlite3.connect(str(db_path))
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='remote_sensing_features'"
        ).fetchone()
        if has_table:
            ndvi = pd.read_sql_query(
                "SELECT unit_id, crop_year, ndvi_anomaly FROM remote_sensing_features "
                "WHERE crop_id = ?", conn, params=(crop_id,),
            ).drop_duplicates(["unit_id", "crop_year"])
        else:
            ndvi = pd.DataFrame(columns=["unit_id", "crop_year", "ndvi_anomaly"])
    finally:
        conn.close()
    panel = panel.merge(ndvi, on=["unit_id", "crop_year"], how="left")
    panel["ndvi_anomaly"] = panel["ndvi_anomaly"].fillna(0.0)
    return panel


def ndvi_predictor() -> PredictorSpec:
    """Satellite crop-health predictor: below-normal greenness as a yield shortfall.

    ``ndvi_shortfall = max(0, -ndvi_anomaly)`` — a season greener than normal is
    neutral, while below-normal greenness (visible crop stress) reduces yield,
    matching the non-negative damage-model sign convention.
    """
    return PredictorSpec(
        "ndvi_shortfall",
        lambda df: np.maximum(0.0, -df["ndvi_anomaly"].to_numpy(dtype="float64")),
    )


def fit_index(
    db_path: Path = DEFAULT_DB_PATH,
    crop_id: str = "winter_wheat",
    yield_source: str = "OMAFRA",
    climate_source: str = "ERA5-Land",
    predictors: Optional[List[PredictorSpec]] = None,
    include_twin: bool = False,
    include_ndvi: bool = False,
) -> Tuple[CalibrationResult, CalibratedIndex]:
    """Fit the multi-factor index and return (result, callable index).

    Defaults calibrate on the **real** panel (OMAFRA yields x ERA5-Land climate);
    pass ``yield_source='MOCK', climate_source='MOCK'`` to calibrate on synthetic
    data instead. Set ``include_twin=True`` to append the process-based digital
    twin's compounding-stress index, and ``include_ndvi=True`` to append the
    satellite crop-health (NDVI shortfall) predictor.
    """
    predictors = predictors or default_predictors()
    if include_twin:
        predictors = predictors + [twin_predictor(crop_id)]
    if include_ndvi:
        predictors = predictors + [ndvi_predictor()]
    panel = _load_calibration_panel(db_path, crop_id, yield_source, climate_source)
    if include_ndvi:
        panel = _attach_ndvi(panel, db_path, crop_id)

    # Build the raw predictor matrix.
    X_raw = np.column_stack([spec.builder(panel) for spec in predictors])
    y = panel["yield_t_ha"].to_numpy(dtype="float64")
    years = panel["crop_year"].to_numpy(dtype="float64")
    units = panel["unit_id"].to_numpy()

    # Within-unit detrending: remove each unit's own yield trend and centre the
    # predictors on their unit means, so we fit the *anomaly* relationship.
    y_dt = np.zeros_like(y)
    Xc = np.zeros_like(X_raw)
    unit_trend: Dict[int, Tuple[float, float]] = {}
    for u in np.unique(units):
        mask = units == u
        resid, slope = detrend(years[mask], y[mask])
        y_dt[mask] = resid
        # Per-unit intercept so intercept + slope*year reproduces this unit's
        # own trend line exactly (fixed-effects baseline).
        intercept = float(np.mean(y[mask]) - slope * np.mean(years[mask]))
        unit_trend[int(u)] = (float(slope), intercept)
        Xc[mask] = X_raw[mask] - X_raw[mask].mean(axis=0, keepdims=True)

    shared_slope = float(np.mean([s for s, _ in unit_trend.values()]))

    # Least-squares fit of the damage anomaly:  -y_dt = Xc @ beta_damage.
    # (Damage reduces yield, so we regress the negative residual.)
    beta, *_ = np.linalg.lstsq(Xc, -y_dt, rcond=None)
    # Physical sign constraint: damage predictors cannot *raise* yield. Projected
    # gradient refit keeps only the non-negative directions (a defensible,
    # monotone damage model) instead of naively clipping a joint fit.
    beta = _nonneg_lstsq(Xc, -y_dt, beta)

    # Reconstruct the index and score it.
    index_dt = -(Xc @ beta)                       # detrended index anomaly
    r2_dt = r_squared(y_dt, index_dt)

    # Lift each unit's baseline to a DAMAGE-FREE potential: the observed trend
    # line already embeds mean historical damage, so we add the mean damage back
    # to the intercept before subtracting the full per-year damage. Otherwise the
    # mean damage is double-counted and the raw reconstruction is biased low.
    unit_potential: Dict[int, Tuple[float, float]] = {}
    for u, (slope, intercept) in unit_trend.items():
        mask = units == u
        mean_damage = float(X_raw[mask].mean(axis=0) @ beta)
        unit_potential[u] = (slope, intercept + mean_damage)

    index_raw = np.array([
        unit_potential[int(units[i])][1] + unit_potential[int(units[i])][0] * years[i]
        - float(X_raw[i] @ beta)
        for i in range(len(y))
    ])
    r2_raw = r_squared(y, index_raw)

    climate_lookup: Dict[Tuple[int, int], Dict[str, float]] = {}
    for i, row in panel.iterrows():
        vals = {spec.name: float(X_raw[i, k]) for k, spec in enumerate(predictors)}
        climate_lookup[(int(row["unit_id"]), int(row["crop_year"]))] = vals

    result = CalibrationResult(
        crop_id=crop_id,
        yield_source=yield_source,
        climate_source=climate_source,
        n_records=int(len(panel)),
        n_units=int(len(np.unique(units))),
        predictors=[s.name for s in predictors],
        coefficients={s.name: round(float(b), 6) for s, b in zip(predictors, beta)},
        tech_slope_t_ha_per_year=round(shared_slope, 6),
        unit_intercepts={u: b for u, (_, b) in unit_trend.items()},
        r2_raw=round(r2_raw, 4),
        r2_detrended=round(r2_dt, 4),
        r2_target=R2_TARGET,
        meets_r2_target=bool(r2_dt >= R2_TARGET),
    )
    index = CalibratedIndex(
        crop_id, predictors, beta, unit_potential, climate_lookup
    )
    LOGGER.info(
        "Calibrated %s index on %s x %s: detrended R^2=%.3f (target %.2f) -> %s",
        crop_id, yield_source, climate_source, r2_dt, R2_TARGET,
        "PASS" if result.meets_r2_target else "FAIL",
    )
    return result, index


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import json
    p = argparse.ArgumentParser(description="Calibrate the FarmRisk.AI multi-factor index.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--crop", default="winter_wheat")
    p.add_argument("--yield-source", default="OMAFRA")
    p.add_argument("--climate-source", default="ERA5-Land")
    p.add_argument("--include-twin", action="store_true",
                   help="Append the digital-twin compounding-stress predictor.")
    p.add_argument("--include-ndvi", action="store_true",
                   help="Append the satellite crop-health (NDVI) predictor.")
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    result, _ = fit_index(
        db_path=args.db, crop_id=args.crop,
        yield_source=args.yield_source, climate_source=args.climate_source,
        include_twin=args.include_twin, include_ndvi=args.include_ndvi,
    )
    print(f"\nCalibration — {result.crop_id}  ({result.yield_source} x {result.climate_source})")
    print(f"  records: {result.n_records}   units: {result.n_units}")
    print(f"  tech slope: {result.tech_slope_t_ha_per_year} t/ha/yr")
    print("  damage coefficients:")
    for k, v in result.coefficients.items():
        print(f"    {k:<18}: {v}")
    print(f"  R^2 raw       : {result.r2_raw}")
    print(f"  R^2 detrended : {result.r2_detrended}  (target {result.r2_target}) -> "
          f"{'PASS' if result.meets_r2_target else 'FAIL'}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result.to_dict(), indent=2))
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
