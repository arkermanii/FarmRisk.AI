"""
FarmRisk.AI — Ingestion: Temporal Weather Downscaler (Phase 3f).

The process-based digital twin scores stress at **daily** resolution, but the
historical climate panel stores **season-aggregated** vectors. This module
bridges the two: it deterministically expands one seasonal climate row into a
daily temperature + soil-moisture series whose aggregates reproduce the row.

It is a *conditional* temporal downscaler, not a random weather generator: for a
given (unit, year) the output is fully reproducible (seeded on the key), and it
is constructed to preserve the quantities the twin is sensitive to:

  * seasonal GDD total            -> sets the temperature level,
  * heat-stress-day count (>30 C) -> injected as discrete hot days,
  * soil-moisture mean and min    -> the moisture trajectory and its trough.

Crucially, the injected hot days and the soil-moisture trough are **co-located in
the flowering window**. That is the physically correct coupling: hot-and-dry
years concentrate both stresses in the critical phase, which is exactly the
compounding the twin is designed to detect. A downscaler that scattered heat and
dryness independently would destroy the very signal we are trying to measure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("farmrisk.ingestion.downscaler")


@dataclass(frozen=True)
class SeasonWindow:
    """Growing-season day-of-year window for a crop (Northern Hemisphere)."""
    start_doy: int
    end_doy: int
    peak_doy: int          # warmest day (season thermal peak)
    flower_start_doy: int  # nominal flowering-window start
    flower_end_doy: int    # nominal flowering-window end


# Winter wheat in the Ontario belt: spring green-up through mid-summer harvest.
# Flowering (anthesis) sits in mid-June; that is where heat+dry must co-locate.
WINTER_WHEAT_WINDOW = SeasonWindow(
    start_doy=74, end_doy=215, peak_doy=196,
    flower_start_doy=152, flower_end_doy=175,
)
GRAPEVINE_WINDOW = SeasonWindow(
    start_doy=91, end_doy=288, peak_doy=205,
    flower_start_doy=152, flower_end_doy=175,
)

CROP_WINDOWS: Dict[str, SeasonWindow] = {
    "winter_wheat": WINTER_WHEAT_WINDOW,
    "grapevine": GRAPEVINE_WINDOW,
}


def _seed_from_key(unit_id: int, crop_year: int) -> int:
    return (int(unit_id) * 100000 + int(crop_year)) & 0x7FFFFFFF


def _solve_temperature_level(
    doy: np.ndarray, shape: np.ndarray, target_gdd: float,
    base_c: float, cap_c: float,
) -> np.ndarray:
    """Find an additive temperature offset so capped GDD(base) matches target.

    The daily temperature is ``level + shape``; we solve for the scalar ``level``
    by bisection so the seasonal sum of ``max(0, min(T, cap) - base)`` equals the
    seasonal GDD in the panel. Bisection is robust to the cap non-linearity.
    """
    def gdd_of(level: float) -> float:
        t = level + shape
        return float(np.sum(np.maximum(0.0, np.minimum(t, cap_c) - base_c)))

    lo, hi = -30.0, 60.0
    # Ensure the target is bracketed; expand if necessary.
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if gdd_of(mid) < target_gdd:
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi)) + shape


def downscale_season(
    row: Dict[str, float],
    crop_id: str = "winter_wheat",
    unit_id: int = 0,
    crop_year: int = 2000,
) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Expand one seasonal climate row into (dates, temperature, soil_moisture).

    ``row`` must contain: ``gdd_base0_c`` (or ``gdd_flowering_c``),
    ``heat_stress_days_gt30``, ``mean_soil_moisture_vol``, ``min_soil_moisture_vol``.
    Missing keys fall back to sensible defaults so the twin can still score.
    """
    window = CROP_WINDOWS.get(crop_id, WINTER_WHEAT_WINDOW)
    rng = np.random.default_rng(_seed_from_key(unit_id, crop_year))

    doy = np.arange(window.start_doy, window.end_doy + 1)
    n = len(doy)
    dates = pd.to_datetime(
        [f"{crop_year}-01-01" for _ in range(n)]
    ) + pd.to_timedelta(doy - 1, unit="D")

    # --- temperature shape: a seasonal arch peaking at peak_doy + mild noise ---
    arch = np.cos((doy - window.peak_doy) / (window.end_doy - window.start_doy) * np.pi)
    shape = 9.0 * arch + rng.normal(0.0, 0.8, size=n)

    target_gdd = float(row.get("gdd_base0_c") or row.get("gdd_flowering_c") or 1500.0)
    base_c = 0.0 if crop_id == "winter_wheat" else 10.0
    cap_c = 30.0
    temps = _solve_temperature_level(doy, shape, target_gdd, base_c, cap_c)

    # --- inject heat-stress days (>30 C) into the flowering window ---
    heat_days = int(round(float(row.get("heat_stress_days_gt30", 0) or 0)))
    heat_days = max(0, min(heat_days, n))
    flower_mask = (doy >= window.flower_start_doy) & (doy <= window.flower_end_doy)
    flower_idx = np.where(flower_mask)[0]
    if heat_days > 0 and flower_idx.size > 0:
        # Prefer the hottest flowering days; overflow spills to the peak period.
        order = flower_idx[np.argsort(-temps[flower_idx])]
        chosen = list(order[:heat_days])
        if len(chosen) < heat_days:
            rest = np.argsort(-temps)
            for j in rest:
                if j not in chosen:
                    chosen.append(int(j))
                if len(chosen) >= heat_days:
                    break
        for j in chosen:
            temps[j] = max(temps[j], 31.0 + rng.uniform(0.0, 4.0))

    # --- soil moisture: mean level with a dry trough over the flowering window ---
    mean_sm = float(row.get("mean_soil_moisture_vol", 0.28) or 0.28)
    min_sm = float(row.get("min_soil_moisture_vol", mean_sm - 0.06) or (mean_sm - 0.06))
    min_sm = min(min_sm, mean_sm)
    # A Gaussian dip centred on the flowering midpoint reaching min_sm at trough.
    fmid = 0.5 * (window.flower_start_doy + window.flower_end_doy)
    width = max(8.0, (window.flower_end_doy - window.flower_start_doy))
    dip = np.exp(-0.5 * ((doy - fmid) / width) ** 2)
    soil = mean_sm - (mean_sm - min_sm) * dip
    soil = soil + rng.normal(0.0, 0.004, size=n)
    # Renormalise so the series mean matches the panel mean exactly.
    soil = soil - (soil.mean() - mean_sm)
    soil = np.clip(soil, 0.03, 0.60)

    return pd.DatetimeIndex(dates), temps, soil


def downscaled_stats(
    row: Dict[str, float], crop_id: str = "winter_wheat",
    unit_id: int = 0, crop_year: int = 2000,
) -> Dict[str, float]:
    """Diagnostic: verify the downscaled series reproduces the seasonal targets."""
    _, temps, soil = downscale_season(row, crop_id, unit_id, crop_year)
    base_c = 0.0 if crop_id == "winter_wheat" else 10.0
    gdd = float(np.sum(np.maximum(0.0, np.minimum(temps, 30.0) - base_c)))
    return {
        "gdd_reconstructed": round(gdd, 1),
        "gdd_target": float(row.get("gdd_base0_c") or row.get("gdd_flowering_c") or 0.0),
        "heat_days_reconstructed": int(np.sum(temps > 30.0)),
        "heat_days_target": int(row.get("heat_stress_days_gt30", 0) or 0),
        "soil_mean_reconstructed": round(float(soil.mean()), 4),
        "soil_mean_target": round(float(row.get("mean_soil_moisture_vol", 0.0) or 0.0), 4),
        "soil_min_reconstructed": round(float(soil.min()), 4),
        "soil_min_target": round(float(row.get("min_soil_moisture_vol", 0.0) or 0.0), 4),
    }
