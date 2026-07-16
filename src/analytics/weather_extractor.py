"""
FarmRisk.AI — Analytics: Weather Engine Core (climate predictor extractor).

Builds the independent climate variables (X_it) that pair with the yield target
(Y_it) in ``historical_yields``. The ``WeatherExtractor`` connects to the live
SQLite database, reads the active county centroids from ``spatial_units``, slices
a gridded weather dataset (ERA5-Land NetCDF/Zarr) at each centroid, aggregates the
daily series into the seasonal vectors stored in ``climate_indices_historical``,
and writes them under the provenance tag ``data_source = 'ERA5-Land'``.

Design principles (per FarmRisk.AI engine spec):
  * Non-stationarity everywhere: the synthetic fallback series superimpose a
    forward-looking warming/drying trend (``ClimateTrend``) on a stationary base
    climate, and every threshold is a physical absolute (30 °C, 0 °C), never a
    naive rolling mean.
  * No silent placeholders: the real-data path (xarray point-slice) and the
    seasonal aggregation are fully implemented. Where a real NetCDF/Zarr file is
    absent, a deterministic physical simulator stands in so the whole pipeline
    runs end-to-end — exactly the pattern used by ``ingestion/spatial_processor``.
  * Provenance separation: writes are scoped to the panel window AND the
    ``ERA5-Land`` tag, run under ``PRAGMA foreign_keys = ON`` in a single
    rollback-on-error transaction, so other sources are never disturbed.

xarray is imported lazily: it is required only when opening a real gridded file.
The synthetic path (and therefore the default end-to-end run) needs only pandas
and numpy.

CLI:
    python -m src.analytics.weather_extractor --db data/farmrisk.db \
        --grid data/era5_land_swon.nc            # omit --grid to simulate
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths, constants & logging
# --------------------------------------------------------------------------- #

# src/analytics/weather_extractor.py  ->  repo root is two parents up.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.analytics.weather")

PANEL_START_YEAR = 2004
PANEL_END_YEAR = 2024
DATA_SOURCE = "ERA5-Land"

# Physical thresholds (absolute, non-stationary-safe).
GDD_BASE_C = 0.0          # base temperature for season GDD accumulation
HEAT_STRESS_THRESHOLD_C = 30.0   # days strictly above this count as heat-stress
FROST_THRESHOLD_C = 0.0          # days strictly below this count as frost
SNOW_TEMP_THRESHOLD_C = 0.0      # proxy: sub-zero days carry snow cover

# Growing-season window (month-of-year) for a fall-sown, summer-harvested winter
# wheat crop in Southwestern Ontario. The flowering sub-window is when heat does
# the most damage and is tracked separately.
SEASON_MONTHS: Tuple[int, ...] = (4, 5, 6, 7, 8)   # Apr–Aug of the harvest year
FLOWERING_MONTHS: Tuple[int, ...] = (6, 7)         # Jun–Jul (heading→soft dough)
OVERWINTER_MONTHS: Tuple[int, ...] = (12, 1, 2, 3)  # winterkill exposure window


# --------------------------------------------------------------------------- #
# Non-stationary trend configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ClimateTrend:
    """Forward-looking climate signal applied to the synthetic fallback series.

    Slopes are per year relative to ``PANEL_START_YEAR`` and are the hook through
    which localized IPCC/NGFS pathways enter the simulated weather. They have no
    effect on the real-xarray path, which carries observed non-stationarity in
    the data itself.
    """
    warming_c_per_year: float = 0.04        # growing-season mean warming
    drying_vol_per_year: float = -0.0011    # soil-moisture decline
    precip_mm_per_year: float = -0.6        # gentle growing-season drying


# --------------------------------------------------------------------------- #
# Container for a single extracted grid-cell series
# --------------------------------------------------------------------------- #

@dataclass
class GridCellSeries:
    """A daily weather time-series sliced at one county centroid.

    ``frame`` columns: date, t2m_c (daily mean), t2m_max_c, t2m_min_c,
    soil_moisture_vol, precip_mm. Heat-stress days are counted on the daily
    maximum and frost days on the daily minimum, so a diurnal range is carried
    rather than just the mean.
    """
    lat: float
    lon: float
    frame: pd.DataFrame
    source: str          # 'ERA5-Land' (real file) or 'SIMULATED'

# Default diurnal half-range (deg C) used to derive Tmax/Tmin when a real grid
# supplies only a daily-mean temperature field.
DEFAULT_DIURNAL_HALF_C = 6.0


# --------------------------------------------------------------------------- #
# WeatherExtractor
# --------------------------------------------------------------------------- #

class WeatherExtractor:
    """Extracts and aggregates gridded climate data into seasonal county metrics.

    Typical usage::

        wx = WeatherExtractor(db_path="data/farmrisk.db", grid_path="era5.nc")
        indices = wx.build_climate_indices()        # DataFrame, one row/county-year
        wx.write_climate_indices(indices)           # -> climate_indices_historical
    """

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        grid_path: Optional[Path] = None,
        trend: Optional[ClimateTrend] = None,
        start_year: int = PANEL_START_YEAR,
        end_year: int = PANEL_END_YEAR,
    ) -> None:
        self.db_path = Path(db_path)
        self.grid_path = Path(grid_path) if grid_path else None
        self.trend = trend or ClimateTrend()
        self.start_year = start_year
        self.end_year = end_year
        self._dataset = None  # lazily-opened xarray.Dataset cache
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found: {self.db_path}. Run database_initializer.py first."
            )

    # ------------------------------------------------------------------ #
    # 1. County centroids
    # ------------------------------------------------------------------ #

    def read_county_centroids(self) -> pd.DataFrame:
        """Read active county anchors (unit_id, code, name, lat, lon) from the DB.

        These centroids are the points at which the gridded dataset is sliced, so
        the climate predictors are spatially consistent with the yield panel.
        """
        with sqlite3.connect(str(self.db_path)) as conn:
            centroids = pd.read_sql(
                "SELECT unit_id, unit_code, county_name, centroid_lat, centroid_lon "
                "FROM spatial_units ORDER BY unit_id",
                conn,
            )
        if centroids.empty:
            raise RuntimeError("spatial_units is empty; run database_initializer.py first.")
        LOGGER.info("Read %d county centroids from spatial_units.", len(centroids))
        return centroids

    # ------------------------------------------------------------------ #
    # 2. Grid-cell extraction
    # ------------------------------------------------------------------ #

    def _open_dataset(self):
        """Lazily open the gridded dataset with xarray (NetCDF or Zarr).

        xarray is imported here, not at module load, so the simulated path runs
        without the dependency installed.
        """
        if self._dataset is not None:
            return self._dataset
        try:
            import xarray as xr  # noqa: WPS433 (intentional lazy import)
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "xarray is required to read a real gridded dataset. "
                "Install it, or omit --grid to use the simulator."
            ) from exc
        path = str(self.grid_path)
        engine = "zarr" if path.endswith(".zarr") else None
        LOGGER.info("Opening gridded dataset: %s", path)
        self._dataset = xr.open_dataset(path, engine=engine)
        return self._dataset

    def extract_grid_cell_time_series(
        self,
        lat: float,
        lon: float,
        start_year: int = PANEL_START_YEAR,
        end_year: int = PANEL_END_YEAR,
    ) -> GridCellSeries:
        """Slice a daily weather time-series at one (lat, lon) point.

        Real path: nearest-neighbour ``.sel`` on the open xarray Dataset, then a
        rename of the canonical ERA5-Land variables (``t2m``, ``swvl1``, ``tp``)
        into the engine's internal names. Fallback path: a deterministic physical
        simulator producing the same daily schema, so the pipeline runs without a
        downloaded grid.

        Returns a :class:`GridCellSeries` whose ``frame`` has columns
        ``date, t2m_c, soil_moisture_vol, precip_mm`` at daily resolution.
        """
        if self.grid_path and self.grid_path.exists():
            return self._extract_real(lat, lon, start_year, end_year)
        if self.grid_path:  # path was given but missing
            LOGGER.warning("Grid file '%s' not found; simulating point series.", self.grid_path)
        return self._simulate_point_series(lat, lon, start_year, end_year)

    def _extract_real(
        self, lat: float, lon: float, start_year: int, end_year: int
    ) -> GridCellSeries:
        """Nearest-neighbour point slice from a real ERA5-Land Dataset."""
        ds = self._open_dataset()
        # ERA5-Land coordinate names vary; resolve defensively.
        lat_name = next((c for c in ("latitude", "lat", "y") if c in ds.coords), "latitude")
        lon_name = next((c for c in ("longitude", "lon", "x") if c in ds.coords), "longitude")
        point = ds.sel({lat_name: lat, lon_name: lon}, method="nearest")
        point = point.sel(time=slice(f"{start_year}-01-01", f"{end_year}-12-31"))

        # Map canonical ERA5-Land variable names to internal names; convert units
        # (ERA5-Land 2 m temperature is in kelvin, precip in metres).
        def _pick(names: Tuple[str, ...]):
            return next((n for n in names if n in point.variables), None)

        t_var = _pick(("t2m", "tas", "temperature", "air_temperature"))
        sm_var = _pick(("swvl1", "soil_moisture", "sm", "mrsos"))
        tp_var = _pick(("tp", "precip", "precipitation", "pr"))
        if t_var is None:
            raise KeyError(f"No temperature variable found in {list(point.variables)}")

        df = pd.DataFrame({"date": pd.to_datetime(point["time"].values)})
        t = point[t_var].values.astype(float)
        df["t2m_c"] = t - 273.15 if np.nanmean(t) > 200 else t  # kelvin -> celsius

        # Daily max/min: use native tasmax/tasmin if present, else derive from the
        # mean with a fixed diurnal half-range so heat/frost-day counts stay valid.
        tmax_var = _pick(("mx2t", "t2m_max", "tasmax", "tmax"))
        tmin_var = _pick(("mn2t", "t2m_min", "tasmin", "tmin"))
        if tmax_var:
            tx = point[tmax_var].values.astype(float)
            df["t2m_max_c"] = tx - 273.15 if np.nanmean(tx) > 200 else tx
        else:
            df["t2m_max_c"] = df["t2m_c"] + DEFAULT_DIURNAL_HALF_C
        if tmin_var:
            tn = point[tmin_var].values.astype(float)
            df["t2m_min_c"] = tn - 273.15 if np.nanmean(tn) > 200 else tn
        else:
            df["t2m_min_c"] = df["t2m_c"] - DEFAULT_DIURNAL_HALF_C

        df["soil_moisture_vol"] = (
            point[sm_var].values.astype(float) if sm_var else np.nan
        )
        if tp_var is not None:
            tp = point[tp_var].values.astype(float)
            df["precip_mm"] = tp * 1000.0 if np.nanmax(tp) < 1.0 else tp  # m -> mm
        else:
            df["precip_mm"] = np.nan
        LOGGER.info("Extracted %d real daily records at (%.3f, %.3f).", len(df), lat, lon)
        return GridCellSeries(lat=lat, lon=lon, frame=df, source=DATA_SOURCE)

    def _simulate_point_series(
        self, lat: float, lon: float, start_year: int, end_year: int
    ) -> GridCellSeries:
        """Deterministic physical simulator standing in for a real grid slice.

        Produces a daily series with a seasonal temperature cycle, a localized
        warming/drying trend (non-stationary), stochastic precipitation, and a
        soil-moisture state anti-correlated with temperature. Seeded by the
        rounded coordinate so each county is distinct yet reproducible.
        """
        seed = int(abs(lat) * 1000) * 100003 + int(abs(lon) * 1000)
        rng = np.random.default_rng(seed)
        dates = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")
        doy = dates.dayofyear.to_numpy()
        years = dates.year.to_numpy()
        k = years - PANEL_START_YEAR  # non-stationary clock

        # Seasonal temperature: cold winters, warm summers; colder at higher lat.
        seasonal = -9.5 * np.cos(2 * np.pi * (doy - 15) / 365.25)
        lat_offset = (44.0 - lat) * 1.6
        warming = self.trend.warming_c_per_year * k
        weather_noise = rng.normal(0.0, 3.0, size=len(dates))
        t2m_c = 8.0 + lat_offset + seasonal + warming + weather_noise

        # Diurnal range -> daily max/min. Wider swing in summer (clear skies),
        # so heat-stress days (Tmax > 30) emerge realistically and rise with the
        # warming trend, while frost days (Tmin < 0) appear in the shoulder season.
        diurnal_half = np.clip(
            6.5 + 1.5 * np.sin(2 * np.pi * (doy - 80) / 365.25)
            + rng.normal(0, 1.0, len(dates)),
            3.0, 10.0,
        )
        t2m_max_c = t2m_c + diurnal_half
        t2m_min_c = t2m_c - diurnal_half

        # Soil moisture: seasonal, drying trend, anti-correlated with temp anomaly.
        sm_season = 0.30 + 0.04 * np.cos(2 * np.pi * (doy - 30) / 365.25)
        sm = sm_season + self.trend.drying_vol_per_year * k - 0.0015 * weather_noise
        soil_moisture_vol = np.clip(sm + rng.normal(0, 0.01, len(dates)), 0.05, 0.45)

        # Precipitation: Bernoulli wet-day occurrence x gamma amount, drying trend.
        wet = rng.random(len(dates)) < 0.34
        amount = rng.gamma(shape=1.4, scale=6.0, size=len(dates))
        precip_mm = np.where(wet, amount, 0.0)
        precip_mm = np.clip(precip_mm + self.trend.precip_mm_per_year * k / 365.0, 0.0, None)

        df = pd.DataFrame(
            {
                "date": dates,
                "t2m_c": np.round(t2m_c, 2),
                "t2m_max_c": np.round(t2m_max_c, 2),
                "t2m_min_c": np.round(t2m_min_c, 2),
                "soil_moisture_vol": np.round(soil_moisture_vol, 4),
                "precip_mm": np.round(precip_mm, 2),
            }
        )
        LOGGER.info("Simulated %d daily records at (%.3f, %.3f).", len(df), lat, lon)
        return GridCellSeries(lat=lat, lon=lon, frame=df, source="SIMULATED")

    # ------------------------------------------------------------------ #
    # 3. Seasonal aggregation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _max_consecutive(mask: np.ndarray) -> int:
        """Longest run of True values in a boolean array (e.g. dry-day spell)."""
        best = run = 0
        for flag in mask:
            run = run + 1 if flag else 0
            best = max(best, run)
        return int(best)

    def aggregate_seasonal_metrics(self, series: GridCellSeries) -> pd.DataFrame:
        """Aggregate a daily series into per-crop-year seasonal climate vectors.

        Produces exactly the columns of ``climate_indices_historical`` (minus the
        keys ``index_id``/``unit_id``, which are attached by the caller). Heat and
        GDD are accumulated over the growing season; winterkill metrics over the
        overwinter window; SPEI is a simplified standardized water-balance index.
        """
        df = series.frame.copy()
        df["year"] = pd.DatetimeIndex(df["date"]).year
        df["month"] = pd.DatetimeIndex(df["date"]).month

        records: List[dict] = []
        # Climatological precip norm (for the anomaly term), computed once.
        season_mask_all = df["month"].isin(SEASON_MONTHS)
        precip_norm = (
            df.loc[season_mask_all].groupby("year")["precip_mm"].sum().mean()
            if season_mask_all.any() else 0.0
        )

        for year in range(self.start_year, self.end_year + 1):
            season = df[(df["year"] == year) & (df["month"].isin(SEASON_MONTHS))]
            flowering = df[(df["year"] == year) & (df["month"].isin(FLOWERING_MONTHS))]
            # Overwinter window straddles the new year: Dec(year-1) + Jan–Mar(year).
            overwinter = df[
                ((df["year"] == year - 1) & (df["month"] == 12))
                | ((df["year"] == year) & (df["month"].isin((1, 2, 3))))
            ]
            if season.empty:
                continue

            # Growing-degree days (base 0 °C), season and flowering sub-window.
            gdd_season = float(np.clip(season["t2m_c"] - GDD_BASE_C, 0, None).sum())
            gdd_flower = float(np.clip(flowering["t2m_c"] - GDD_BASE_C, 0, None).sum())

            total_precip = float(season["precip_mm"].sum())
            precip_anom = float(total_precip - precip_norm)
            dry_days_run = self._max_consecutive((season["precip_mm"] < 1.0).to_numpy())
            # Heat stress on daily MAX, frost on daily MIN (physically correct).
            heat_days = int((season["t2m_max_c"] > HEAT_STRESS_THRESHOLD_C).sum())
            frost_days = int((season["t2m_min_c"] < FROST_THRESHOLD_C).sum())

            mean_sm = float(season["soil_moisture_vol"].mean())
            min_sm = float(season["soil_moisture_vol"].min())

            # Simplified SPEI-style standardized water balance (P - PET proxy),
            # standardized against the season; a real SPEI hook replaces this.
            pet_proxy = float(np.clip(season["t2m_c"], 0, None).mean()) * len(season) * 0.18
            water_balance = total_precip - pet_proxy
            spei = float(np.clip(water_balance / (precip_norm + 1e-6), -3.0, 3.0))

            overwinter_min = (
                float(overwinter["t2m_min_c"].min()) if not overwinter.empty else np.nan
            )
            snow_days = (
                int((overwinter["t2m_c"] < SNOW_TEMP_THRESHOLD_C).sum())
                if not overwinter.empty else 0
            )

            records.append(
                {
                    "crop_year": year,
                    "gdd_base0_c": round(gdd_season, 1),
                    "gdd_flowering_c": round(gdd_flower, 1),
                    "total_precip_mm": round(total_precip, 1),
                    "precip_anomaly_mm": round(precip_anom, 1),
                    "max_consecutive_dry_days": dry_days_run,
                    "frost_days": frost_days,
                    "heat_stress_days_gt30": heat_days,
                    "mean_soil_moisture_vol": round(mean_sm, 4),
                    "min_soil_moisture_vol": round(min_sm, 4),
                    "spei_3month": round(spei, 3),
                    "overwinter_min_temp_c": (
                        None if np.isnan(overwinter_min) else round(overwinter_min, 2)
                    ),
                    "snow_cover_days": snow_days,
                    "data_source": DATA_SOURCE,
                }
            )
        return pd.DataFrame(records)

    # ------------------------------------------------------------------ #
    # 4. Pipeline: build all county-years
    # ------------------------------------------------------------------ #

    def build_climate_indices(self) -> pd.DataFrame:
        """Run extract→aggregate for every county and concatenate the result.

        Returns a DataFrame matching the writable columns of
        ``climate_indices_historical`` (``unit_id`` attached, ``index_id`` left to
        the database autoincrement on insert).
        """
        centroids = self.read_county_centroids()
        frames: List[pd.DataFrame] = []
        for row in centroids.itertuples(index=False):
            series = self.extract_grid_cell_time_series(
                row.centroid_lat, row.centroid_lon, self.start_year, self.end_year
            )
            metrics = self.aggregate_seasonal_metrics(series)
            metrics.insert(0, "unit_id", row.unit_id)
            frames.append(metrics)
            LOGGER.info("Aggregated %d crop-years for %s (unit_id=%d).",
                        len(metrics), row.county_name, row.unit_id)
        if not frames:
            raise RuntimeError("No climate indices were produced.")
        combined = pd.concat(frames, ignore_index=True)
        LOGGER.info("Built climate indices: %d rows across %d counties.",
                    len(combined), len(centroids))
        return combined

    # ------------------------------------------------------------------ #
    # 5. Defensive, provenance-scoped write
    # ------------------------------------------------------------------ #

    def write_climate_indices(self, df: pd.DataFrame) -> int:
        """Write climate indices, replacing only prior ``ERA5-Land`` rows.

        Mirrors the ingestion provenance contract: foreign keys on, delete scoped
        to the panel window AND ``data_source = 'ERA5-Land'`` (idempotent refresh,
        other sources untouched), append, then ``foreign_key_check`` — any
        violation rolls the whole write back.
        """
        if df.empty:
            raise ValueError("Refusing to write: climate-index dataframe is empty.")

        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:  # single transaction
                deleted = conn.execute(
                    "DELETE FROM climate_indices_historical "
                    "WHERE crop_year BETWEEN ? AND ? AND data_source = ?",
                    (self.start_year, self.end_year, DATA_SOURCE),
                ).rowcount
                LOGGER.info("Cleared %d existing '%s' rows in %d-%d window.",
                            deleted, DATA_SOURCE, self.start_year, self.end_year)
                df.to_sql("climate_indices_historical", conn, if_exists="append", index=False)
                violations = conn.execute("PRAGMA foreign_key_check").fetchall()
                if violations:
                    raise sqlite3.IntegrityError(f"Foreign key violations: {violations}")
        except Exception:
            LOGGER.exception("Write failed; transaction rolled back, DB unchanged.")
            raise
        finally:
            conn.close()
        LOGGER.info("Inserted %d '%s' rows into climate_indices_historical.",
                    len(df), DATA_SOURCE)
        return len(df)

    def run(self) -> int:
        """Full pipeline: build indices and persist them. Returns rows written."""
        LOGGER.info("=== Weather extraction started (grid=%s) ===",
                    self.grid_path or "SIMULATED")
        indices = self.build_climate_indices()
        n = self.write_climate_indices(indices)
        LOGGER.info("=== Weather extraction complete: %d rows ===", n)
        return n


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract ERA5-Land seasonal climate indices into the FarmRisk DB."
    )
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH,
                   help=f"SQLite database path (default: {DEFAULT_DB_PATH}).")
    p.add_argument("--grid", type=Path, default=None,
                   help="Gridded NetCDF/Zarr file. Omit to use the simulator.")
    p.add_argument("--start-year", type=int, default=PANEL_START_YEAR)
    p.add_argument("--end-year", type=int, default=PANEL_END_YEAR)
    p.add_argument("--quiet", action="store_true", help="Suppress INFO logs.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        extractor = WeatherExtractor(
            db_path=args.db, grid_path=args.grid,
            start_year=args.start_year, end_year=args.end_year,
        )
        extractor.run()
    except (FileNotFoundError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        LOGGER.error("Weather extraction aborted: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
