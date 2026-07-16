"""
FarmRisk.AI — Engine: Biological Stress Function Calibration (Phase 2).

Object-oriented framework that converts the Phase-1 ingestion output
(``data/<asset>_config.json``) into an asset-level biological damage
coefficient. It is built from three composable pieces:

  1. ``PhenologicalTracker`` — a Growing-Degree-Day (GDD) driven phenology
     model. The crop's flowering window is located in *thermal time*, so a cool
     spring, a warm spring, a planting delay, or a non-stationary seasonal shift
     all move the window in calendar time automatically rather than relying on a
     fixed date.

  2. ``CompoundingStressCalculator`` — a daily stress index in which a
     simultaneous heat anomaly and soil-moisture deficit during flowering
     compound *non-linearly* (multiplicative interaction inside an exponential
     dose-response), so joint stress is far more damaging than the sum of the
     individual stresses.

  3. ``YieldLossExporter`` — aggregates the daily stress over each season into a
     bounded biological damage coefficient Y_loss in [0.0, 1.0] and rolls the
     seasons up to an asset-level figure.

Non-stationarity (engine spec rule 3): thresholds and baselines are never fixed
to a naive historical average. They are derived from the asset's own
distribution and can be projected forward to any target year using the
``non_stationary_trend`` vector carried in the config, so the same calibration
can be evaluated under a forward-looking climate state.

Assumptions: Northern-Hemisphere annual growth cycle (one flowering event per
calendar year). Temperatures are daily means in degrees Celsius; soil moisture
is a volumetric fraction in [0, 1].
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

LOGGER = logging.getLogger("farmrisk.engine.biological")


# --------------------------------------------------------------------------- #
# Parameter blocks
# --------------------------------------------------------------------------- #

@dataclass
class PhenologyParameters:
    """Thermal-time configuration for the phenological tracker.

    Defaults are calibrated for wine grapevine (Vitis vinifera): a base
    temperature of 10 C, an upper developmental cap of 30 C above which extra
    heat no longer advances development, and a flowering window expressed in
    accumulated GDD after the spring thermal onset.
    """

    base_temp_c: float = 10.0
    upper_cap_c: float = 30.0
    # Earliest day-of-year at which GDD accumulation may begin (the biofix /
    # nominal planting or dormancy-break floor). Onset is then detected
    # dynamically at or after this DOY.
    earliest_start_doy: int = 60          # ~ March 1
    onset_window_days: int = 7            # smoothing window for onset detection
    flowering_start_gdd: float = 300.0    # GDD (base) at flowering onset
    flowering_end_gdd: float = 450.0      # GDD (base) at flowering completion


@dataclass
class StressParameters:
    """Calibration of the non-linear compounding stress response.

    Heat and moisture stress are first normalised to [0, 1] against
    asset-specific thresholds, then combined through an exponential
    dose-response with an explicit interaction term.

        dose = heat_weight * h
             + moisture_weight * m
             + interaction_weight * (h * m) ** interaction_exponent
        daily_penalty = 1 - exp(-dose)

    The ``interaction_weight`` is intentionally large relative to the marginal
    weights so that the cross term dominates when both stresses are present
    simultaneously — encoding compounding damage. Outside the flowering window
    the interaction term is suppressed and marginal sensitivity is scaled by
    ``non_flowering_sensitivity`` because flowering is the critical phase.
    """

    # Marginal weights are deliberately modest; the interaction weight is the
    # dominant term so that a single stressor causes limited damage while
    # simultaneous heat + moisture stress compounds catastrophically.
    heat_weight: float = 0.6
    moisture_weight: float = 0.5
    interaction_weight: float = 4.0
    interaction_exponent: float = 0.8
    non_flowering_sensitivity: float = 0.15
    # Threshold derivation. Heat stress ramps from ``heat_onset`` to
    # ``heat_saturation``; moisture deficit ramps from ``moisture_onset`` down to
    # ``moisture_saturation``. When None, values are taken from the config's
    # per-variable statistics (data-driven, asset-specific). Moisture deficit
    # begins half a standard deviation below the asset's mean (a genuine dry
    # anomaly) rather than at the mean itself.
    heat_onset_c: Optional[float] = None        # default: temperature p95
    heat_saturation_c: Optional[float] = None    # default: temperature max
    moisture_onset_sigma: float = 0.5            # onset = mean - sigma*std
    moisture_onset_frac: Optional[float] = None  # default: mean - 0.5*std
    moisture_saturation_frac: Optional[float] = None  # default: soil-moisture p05


@dataclass
class AggregationParameters:
    """How daily stress rolls up to seasonal and asset-level Y_loss."""

    # Asset-level rollup across seasons: "mean", "max", or "trend_weighted"
    # (recent seasons weighted more heavily, consistent with non-stationarity).
    method: str = "trend_weighted"
    trend_half_life_seasons: float = 3.0
    # Minimum number of valid days in the flowering window for a season to be
    # scored; otherwise the season is flagged and excluded from the rollup.
    min_flowering_days: int = 3
    # Relative contribution of vegetative (non-flowering) stress to seasonal
    # yield loss. Flowering is the critical phase; vegetative stress only
    # modulates the result, so this is well below 1.0.
    vegetative_weight: float = 0.3


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #

@dataclass
class SeasonPhenology:
    season: int
    onset_date: Optional[str]
    flowering_start_date: Optional[str]
    flowering_end_date: Optional[str]
    flowering_days: int
    peak_gdd: float
    flowering_reached: bool


@dataclass
class SeasonStress:
    season: int
    phenology: SeasonPhenology
    y_loss_season: float
    flowering_mean_heat: float
    flowering_mean_moisture_deficit: float
    flowering_mean_daily_penalty: float
    compounding_days: int
    valid: bool


# --------------------------------------------------------------------------- #
# 1. GDD-driven phenological tracker
# --------------------------------------------------------------------------- #

class PhenologicalTracker:
    """Locate the flowering window in thermal time for each season."""

    def __init__(self, params: Optional[PhenologyParameters] = None) -> None:
        self.params = params or PhenologyParameters()

    def daily_gdd(self, temps: np.ndarray) -> np.ndarray:
        """Single-sine-free GDD: max(0, min(T, cap) - base) per day."""
        p = self.params
        capped = np.minimum(temps, p.upper_cap_c)
        return np.maximum(0.0, capped - p.base_temp_c)

    def _detect_onset_index(
        self, doy: np.ndarray, temps: np.ndarray
    ) -> Optional[int]:
        """First index (>= earliest_start_doy) where smoothed temp exceeds base.

        This makes the season start respond to the actual thermal year — a late,
        cold spring delays onset (and therefore flowering) automatically.
        """
        p = self.params
        n = len(temps)
        eligible = np.where(doy >= p.earliest_start_doy)[0]
        if eligible.size == 0:
            return None
        win = max(1, p.onset_window_days)
        for i in eligible:
            j = min(n, i + win)
            if np.nanmean(temps[i:j]) >= p.base_temp_c:
                return int(i)
        # Thermal threshold never sustained: fall back to the floor DOY so the
        # season is still scored rather than silently dropped.
        return int(eligible[0])

    def track_season(
        self, dates: pd.DatetimeIndex, temps: np.ndarray
    ) -> Tuple[SeasonPhenology, np.ndarray]:
        """Return phenology metadata and a boolean flowering mask for one season."""
        p = self.params
        season = int(dates[0].year)
        doy = dates.dayofyear.to_numpy()
        flowering_mask = np.zeros(len(dates), dtype=bool)

        onset_idx = self._detect_onset_index(doy, temps)
        if onset_idx is None:
            pheno = SeasonPhenology(season, None, None, None, 0, 0.0, False)
            return pheno, flowering_mask

        gdd = self.daily_gdd(temps)
        cumulative = np.zeros(len(temps))
        cumulative[onset_idx:] = np.cumsum(gdd[onset_idx:])
        peak_gdd = float(cumulative[-1])

        in_window = (
            (cumulative >= p.flowering_start_gdd)
            & (cumulative <= p.flowering_end_gdd)
        )
        in_window[:onset_idx] = False
        flowering_mask[in_window] = True

        reached = bool(peak_gdd >= p.flowering_start_gdd)
        if flowering_mask.any():
            idx = np.where(flowering_mask)[0]
            f_start = dates[idx[0]].strftime("%Y-%m-%d")
            f_end = dates[idx[-1]].strftime("%Y-%m-%d")
            f_days = int(flowering_mask.sum())
        else:
            f_start = f_end = None
            f_days = 0

        pheno = SeasonPhenology(
            season=season,
            onset_date=dates[onset_idx].strftime("%Y-%m-%d"),
            flowering_start_date=f_start,
            flowering_end_date=f_end,
            flowering_days=f_days,
            peak_gdd=round(peak_gdd, 2),
            flowering_reached=reached,
        )
        return pheno, flowering_mask


# --------------------------------------------------------------------------- #
# 2. Non-linear compounding stress calculator
# --------------------------------------------------------------------------- #

@dataclass
class StressThresholds:
    heat_onset_c: float
    heat_saturation_c: float
    moisture_onset_frac: float
    moisture_saturation_frac: float


class CompoundingStressCalculator:
    """Daily stress index with non-linear compounding of heat x moisture."""

    def __init__(self, params: Optional[StressParameters] = None) -> None:
        self.params = params or StressParameters()

    # -- threshold resolution (data-driven, non-stationary aware) ----------- #

    def resolve_thresholds(
        self,
        temp_stats: Dict[str, float],
        moisture_stats: Dict[str, float],
        trend_shift: Optional[Dict[str, float]] = None,
    ) -> StressThresholds:
        """Build stress thresholds from asset statistics + optional trend shift.

        ``trend_shift`` (degrees C for temperature, fraction for moisture) is
        added to the thresholds to project the response onto a forward-looking
        climate state. Heat thresholds rise and moisture thresholds fall under a
        warming/drying scenario, so the same physiological response is evaluated
        against a shifted baseline rather than a stationary historical mean.
        """
        p = self.params
        shift = trend_shift or {"temperature": 0.0, "soil_moisture": 0.0}

        heat_onset = (
            p.heat_onset_c if p.heat_onset_c is not None else temp_stats["p95"]
        ) + shift.get("temperature", 0.0)
        heat_sat = (
            p.heat_saturation_c if p.heat_saturation_c is not None else temp_stats["max"]
        ) + shift.get("temperature", 0.0)
        # Guard against degenerate ramp.
        if heat_sat <= heat_onset:
            heat_sat = heat_onset + max(1.0, temp_stats.get("std", 1.0))

        default_onset = moisture_stats["mean"] - p.moisture_onset_sigma * moisture_stats.get("std", 0.0)
        m_onset = (
            p.moisture_onset_frac
            if p.moisture_onset_frac is not None
            else default_onset
        ) + shift.get("soil_moisture", 0.0)
        m_sat = (
            p.moisture_saturation_frac
            if p.moisture_saturation_frac is not None
            else moisture_stats.get("p05", moisture_stats["min"])
        ) + shift.get("soil_moisture", 0.0)
        if m_sat >= m_onset:
            m_sat = m_onset - max(0.02, moisture_stats.get("std", 0.05))

        return StressThresholds(heat_onset, heat_sat, m_onset, m_sat)

    # -- normalised stress components --------------------------------------- #

    @staticmethod
    def heat_stress(temps: np.ndarray, th: StressThresholds) -> np.ndarray:
        """Heat stress in [0, 1]: 0 below onset, 1 at/above saturation."""
        return np.clip(
            (temps - th.heat_onset_c) / (th.heat_saturation_c - th.heat_onset_c),
            0.0, 1.0,
        )

    @staticmethod
    def moisture_deficit(soil: np.ndarray, th: StressThresholds) -> np.ndarray:
        """Moisture-deficit stress in [0, 1]: 0 above onset, 1 at/below saturation."""
        return np.clip(
            (th.moisture_onset_frac - soil) / (th.moisture_onset_frac - th.moisture_saturation_frac),
            0.0, 1.0,
        )

    # -- daily compounding penalty ----------------------------------------- #

    def daily_penalty(
        self,
        temps: np.ndarray,
        soil: np.ndarray,
        flowering_mask: np.ndarray,
        thresholds: StressThresholds,
    ) -> Dict[str, np.ndarray]:
        """Compute the daily stress penalty array and its components.

        Inside the flowering window the interaction term is active, so a day with
        both heat stress and moisture deficit produces damage well in excess of
        the additive case. Outside the window only attenuated marginal stress
        applies (no interaction), reflecting the dominant sensitivity of
        flowering.
        """
        p = self.params
        h = self.heat_stress(temps, thresholds)
        m = self.moisture_deficit(soil, thresholds)

        interaction = p.interaction_weight * np.power(h * m, p.interaction_exponent)

        # Flowering days: full marginal weights + interaction.
        dose_flower = p.heat_weight * h + p.moisture_weight * m + interaction
        # Non-flowering days: attenuated marginal weights, no interaction.
        dose_off = p.non_flowering_sensitivity * (
            p.heat_weight * h + p.moisture_weight * m
        )

        dose = np.where(flowering_mask, dose_flower, dose_off)
        penalty = 1.0 - np.exp(-dose)

        return {
            "penalty": penalty,
            "heat_stress": h,
            "moisture_deficit": m,
            "interaction": interaction,
            "compounding_day": flowering_mask & (h > 0) & (m > 0),
        }


# --------------------------------------------------------------------------- #
# 3. Yield-loss exporter
# --------------------------------------------------------------------------- #

class YieldLossExporter:
    """Aggregate daily stress to seasonal and asset-level Y_loss in [0, 1]."""

    def __init__(self, params: Optional[AggregationParameters] = None) -> None:
        self.params = params or AggregationParameters()

    def season_yield_loss(
        self, daily_penalty: np.ndarray, flowering_mask: np.ndarray
    ) -> float:
        """Aggregate daily penalties into a seasonal Y_loss in [0, 1].

        The coefficient is driven by the *severity* of stress during the
        critical flowering window (the mean daily penalty over that window),
        modulated by a bounded vegetative (non-flowering) contribution. Using
        the window mean rather than a product over every day makes the result
        independent of record length and prevents chronic sub-threshold noise
        from saturating the loss, while a few catastrophic compounding days
        still raise the mean sharply.

            flower_sev = mean(penalty | flowering)
            veg_sev    = mean(penalty | non-flowering)
            Y_loss     = 1 - (1 - flower_sev) * (1 - w_veg * veg_sev)
        """
        penalty = np.clip(daily_penalty, 0.0, 1.0)
        if flowering_mask.any():
            flower_sev = float(penalty[flowering_mask].mean())
        else:
            flower_sev = 0.0
        off = ~flowering_mask
        veg_sev = float(penalty[off].mean()) if off.any() else 0.0
        w_veg = self.params.vegetative_weight
        y_loss = 1.0 - (1.0 - flower_sev) * (1.0 - w_veg * veg_sev)
        return float(np.clip(y_loss, 0.0, 1.0))

    def asset_yield_loss(self, season_losses: List[Tuple[int, float]]) -> float:
        """Roll seasonal losses up to a single asset-level coefficient."""
        if not season_losses:
            return 0.0
        seasons = np.array([s for s, _ in season_losses], dtype=float)
        losses = np.array([v for _, v in season_losses], dtype=float)

        method = self.params.method
        if method == "max":
            return float(losses.max())
        if method == "mean":
            return float(losses.mean())
        if method == "trend_weighted":
            # Exponential recency weighting (non-stationary: future-relevant
            # seasons dominate the calibration).
            half_life = max(1e-6, self.params.trend_half_life_seasons)
            age = seasons.max() - seasons
            weights = np.power(0.5, age / half_life)
            return float(np.average(losses, weights=weights))
        raise ValueError(f"Unknown aggregation method: {method!r}")


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #

@dataclass
class BiologicalReport:
    asset_id: str
    source_config: str
    scenario: str
    projection_year: Optional[int]
    trend_shift_applied: Dict[str, float]
    thresholds: Dict[str, float]
    aggregation_method: str
    seasons: List[SeasonStress]
    y_loss_asset: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["y_loss_asset"] = round(self.y_loss_asset, 6)
        d["y_loss_asset_pct"] = round(self.y_loss_asset * 100.0, 3)
        return d


class BiologicalEngine:
    """End-to-end biological stress calibration for a single asset config."""

    def __init__(
        self,
        phenology: Optional[PhenologyParameters] = None,
        stress: Optional[StressParameters] = None,
        aggregation: Optional[AggregationParameters] = None,
    ) -> None:
        self.tracker = PhenologicalTracker(phenology)
        self.calculator = CompoundingStressCalculator(stress)
        self.exporter = YieldLossExporter(aggregation)

    # -- config loading ----------------------------------------------------- #

    @staticmethod
    def load_config(path: Path) -> dict:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            config = json.load(fh)
        if "series" not in config:
            raise KeyError(
                "Config has no daily 'series'; re-run ingestion with the full "
                "series enabled (omit --no-series) so the engine can score days."
            )
        for key in ("time", "temperature", "soil_moisture"):
            if key not in config["series"]:
                raise KeyError(f"Config series is missing '{key}'.")
        return config

    @staticmethod
    def _trend_shift(config: dict, projection_year: Optional[int]) -> Dict[str, float]:
        """Forward-looking threshold shift from the non-stationary trend vector."""
        if projection_year is None:
            return {"temperature": 0.0, "soil_moisture": 0.0}
        trend = config.get("non_stationary_trend", {})
        ref = trend.get("reference_year", projection_year)
        dt = projection_year - ref
        return {
            "temperature": trend.get("temperature_slope_per_year", 0.0) * dt,
            "soil_moisture": trend.get("soil_moisture_slope_per_year", 0.0) * dt,
        }

    # -- main run ----------------------------------------------------------- #

    def run(
        self, config: dict, source_path: Path, projection_year: Optional[int] = None
    ) -> BiologicalReport:
        series = config["series"]
        dates = pd.to_datetime(series["time"])
        temps = np.asarray(series["temperature"], dtype="float64")
        soil = np.asarray(series["soil_moisture"], dtype="float64")

        temp_stats = config["variables"]["temperature"]
        moisture_stats = config["variables"]["soil_moisture"]
        trend_shift = self._trend_shift(config, projection_year)
        thresholds = self.calculator.resolve_thresholds(
            temp_stats, moisture_stats, trend_shift
        )

        frame = pd.DataFrame({"date": dates, "temp": temps, "soil": soil})
        frame["season"] = frame["date"].dt.year

        season_results: List[SeasonStress] = []
        season_losses: List[Tuple[int, float]] = []

        for season, grp in frame.groupby("season"):
            g_dates = pd.DatetimeIndex(grp["date"].to_numpy())
            g_temp = grp["temp"].to_numpy()
            g_soil = grp["soil"].to_numpy()

            pheno, flowering_mask = self.tracker.track_season(g_dates, g_temp)
            comp = self.calculator.daily_penalty(
                g_temp, g_soil, flowering_mask, thresholds
            )
            y_loss_season = self.exporter.season_yield_loss(
                comp["penalty"], flowering_mask
            )

            valid = pheno.flowering_days >= self.exporter.params.min_flowering_days
            if flowering_mask.any():
                fm = flowering_mask
                mean_heat = float(comp["heat_stress"][fm].mean())
                mean_def = float(comp["moisture_deficit"][fm].mean())
                mean_pen = float(comp["penalty"][fm].mean())
            else:
                mean_heat = mean_def = mean_pen = 0.0

            season_results.append(
                SeasonStress(
                    season=int(season),
                    phenology=pheno,
                    y_loss_season=round(y_loss_season, 6),
                    flowering_mean_heat=round(mean_heat, 4),
                    flowering_mean_moisture_deficit=round(mean_def, 4),
                    flowering_mean_daily_penalty=round(mean_pen, 4),
                    compounding_days=int(comp["compounding_day"].sum()),
                    valid=valid,
                )
            )
            if valid:
                season_losses.append((int(season), y_loss_season))

        y_loss_asset = self.exporter.asset_yield_loss(season_losses)

        return BiologicalReport(
            asset_id=config.get("asset_id", "unknown"),
            source_config=str(source_path),
            scenario=config.get("non_stationary_trend", {}).get("scenario", "n/a"),
            projection_year=projection_year,
            trend_shift_applied={k: round(v, 5) for k, v in trend_shift.items()},
            thresholds={
                "heat_onset_c": round(thresholds.heat_onset_c, 4),
                "heat_saturation_c": round(thresholds.heat_saturation_c, 4),
                "moisture_onset_frac": round(thresholds.moisture_onset_frac, 4),
                "moisture_saturation_frac": round(thresholds.moisture_saturation_frac, 4),
            },
            aggregation_method=self.exporter.params.method,
            seasons=season_results,
            y_loss_asset=y_loss_asset,
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FarmRisk.AI biological stress engine: compute an "
        "asset-level yield-loss coefficient from a Phase-1 config JSON."
    )
    p.add_argument("--config", type=Path, required=True, help="Path to data/<asset>_config.json")
    p.add_argument("--project-year", type=int, default=None,
                   help="Project thresholds forward to this year using the trend vector")
    p.add_argument("--base-temp", type=float, default=10.0, help="GDD base temperature (C)")
    p.add_argument("--upper-cap", type=float, default=30.0, help="GDD upper developmental cap (C)")
    p.add_argument("--flower-start-gdd", type=float, default=300.0, help="GDD at flowering onset")
    p.add_argument("--flower-end-gdd", type=float, default=450.0, help="GDD at flowering completion")
    p.add_argument("--aggregation", choices=["mean", "max", "trend_weighted"],
                   default="trend_weighted", help="Asset-level rollup method")
    p.add_argument("--json-out", type=Path, default=None,
                   help="Optional path to write the full report as JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable info logging")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    engine = BiologicalEngine(
        phenology=PhenologyParameters(
            base_temp_c=args.base_temp,
            upper_cap_c=args.upper_cap,
            flowering_start_gdd=args.flower_start_gdd,
            flowering_end_gdd=args.flower_end_gdd,
        ),
        aggregation=AggregationParameters(method=args.aggregation),
    )
    config = engine.load_config(args.config)
    report = engine.run(config, args.config, projection_year=args.project_year)

    print(f"Asset: {report.asset_id}   scenario: {report.scenario}")
    if report.projection_year is not None:
        print(f"Projected to {report.projection_year}  "
              f"(threshold shift: {report.trend_shift_applied})")
    th = report.thresholds
    print(f"Thresholds  heat onset/sat: {th['heat_onset_c']}/{th['heat_saturation_c']} C   "
          f"moisture onset/sat: {th['moisture_onset_frac']}/{th['moisture_saturation_frac']}")
    print("\nPer-season phenology and stress:")
    header = (f"{'season':>6}  {'onset':>10}  {'flower_start':>12}  {'flower_end':>12}  "
              f"{'days':>4}  {'peakGDD':>8}  {'compound':>8}  {'Y_loss%':>8}")
    print(header)
    print("-" * len(header))
    for s in report.seasons:
        ph = s.phenology
        flag = "" if s.valid else "  (excluded: insufficient flowering days)"
        print(f"{s.season:>6}  {str(ph.onset_date):>10}  {str(ph.flowering_start_date):>12}  "
              f"{str(ph.flowering_end_date):>12}  {ph.flowering_days:>4}  {ph.peak_gdd:>8.1f}  "
              f"{s.compounding_days:>8}  {s.y_loss_season*100:>7.2f}%{flag}")

    print(f"\nAsset-level biological damage coefficient "
          f"(Y_loss, {report.aggregation_method}): "
          f"{report.y_loss_asset:.4f}  ({report.y_loss_asset*100:.2f}%)")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2)
        print(f"\nWrote full report: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
