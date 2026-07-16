"""
FarmRisk.AI — Spatial Ingestion: NetCDF time-series extractor.

Phase 1 ingestion module for the parametric risk engine. It opens a gridded
NetCDF dataset holding daily temperature and soil-moisture fields, extracts an
asset-level (point) time series at a requested latitude/longitude, and writes a
JSON configuration array that downstream engine/pricing stages consume.

Design principles (per FarmRisk.AI engine spec):
  * Non-stationarity is assumed everywhere. The extracted series is paired with
    a forward-looking trend vector (localized warming / drying signal) rather
    than a static historical mean. The trend hook is explicit and overridable
    so localized IPCC/NGFS parameters can be injected per asset.
  * No placeholders: every function below is fully implemented, including the
    synthetic NetCDF generator used to make the module runnable end-to-end.

The module is importable (functions are side-effect free) and runnable as a CLI.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

# --------------------------------------------------------------------------- #
# Paths & logging
# --------------------------------------------------------------------------- #

# src/ingestion/spatial_processor.py  ->  repo root is two parents up.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

LOGGER = logging.getLogger("farmrisk.ingestion.spatial")

# Canonical variable names expected on the grid. Keys are the internal names the
# engine uses; values are accepted aliases that may appear in source NetCDFs.
VARIABLE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "temperature": ("temperature", "t2m", "tas", "air_temperature"),
    "soil_moisture": ("soil_moisture", "swvl1", "sm", "mrsos"),
}


# --------------------------------------------------------------------------- #
# Non-stationary trend hook
# --------------------------------------------------------------------------- #

@dataclass
class TrendVector:
    """Forward-looking, non-stationary climate trend for a single asset.

    Slopes are expressed per year and are applied on top of the observed
    baseline. These default values are deliberately conservative placeholders
    for *structure only* — they are meant to be overridden by localized
    IPCC/NGFS downscaled parameters at calibration time, not used as-is.

    Attributes
    ----------
    temperature_slope_per_year:
        Local warming signal in degrees Celsius per year (e.g. ~+0.03 C/yr
        ~ +0.3 C/decade for a moderate scenario).
    soil_moisture_slope_per_year:
        Local drying/wetting signal in volumetric fraction per year (negative
        for drying basins).
    reference_year:
        Year at which the trend is anchored (trend contribution is zero here).
    scenario:
        Free-text scenario tag (e.g. "NGFS-Delayed", "IPCC-SSP2-4.5").
    """

    temperature_slope_per_year: float = 0.03
    soil_moisture_slope_per_year: float = -0.0008
    reference_year: int = 2020
    scenario: str = "baseline-nonstationary"

    def project(self, years: np.ndarray) -> Dict[str, np.ndarray]:
        """Return the additive trend contribution for each fractional year."""
        delta = years - self.reference_year
        return {
            "temperature": self.temperature_slope_per_year * delta,
            "soil_moisture": self.soil_moisture_slope_per_year * delta,
        }


# --------------------------------------------------------------------------- #
# Synthetic NetCDF generator (keeps the module self-contained / runnable)
# --------------------------------------------------------------------------- #

def generate_simulated_netcdf(
    path: Path,
    *,
    start: str = "2018-01-01",
    end: str = "2023-12-31",
    lat_bounds: Tuple[float, float] = (34.0, 44.0),
    lon_bounds: Tuple[float, float] = (-120.0, -110.0),
    grid_resolution: float = 0.25,
    seed: int = 42,
) -> Path:
    """Create a simulated daily NetCDF with temperature and soil-moisture fields.

    The synthetic fields embed a seasonal cycle, a spatial gradient, a slow
    non-stationary warming/drying trend, and daily noise so that downstream
    extraction and trend-detection logic exercise realistic structure.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    time = pd.date_range(start=start, end=end, freq="D")
    lats = np.arange(lat_bounds[0], lat_bounds[1] + 1e-9, grid_resolution)
    lons = np.arange(lon_bounds[0], lon_bounds[1] + 1e-9, grid_resolution)

    nt, ny, nx = len(time), len(lats), len(lons)
    doy = time.dayofyear.to_numpy()
    years = time.year.to_numpy() + (doy - 1) / 365.25
    trend_years = years - years[0]

    # Seasonal temperature signal (warmer in summer), broadcast over the grid.
    seasonal_t = 15.0 + 12.0 * np.sin(2 * np.pi * (doy - 80) / 365.25)
    # Latitude gradient: cooler toward the poles.
    lat_gradient = (np.mean(lats) - lats) * 0.6  # deg C per degree latitude
    warming = 0.03 * trend_years  # slow non-stationary warming, C/yr

    temp = (
        seasonal_t[:, None, None]
        + lat_gradient[None, :, None]
        + warming[:, None, None]
        + rng.normal(0.0, 1.5, size=(nt, ny, nx))
    ).astype("float32")

    # Soil moisture: inversely related to temperature + seasonal recharge,
    # bounded to a physical [0, 1] volumetric fraction, with a slow drying trend.
    seasonal_sm = 0.30 + 0.10 * np.sin(2 * np.pi * (doy - 260) / 365.25)
    drying = -0.0008 * trend_years
    soil = (
        seasonal_sm[:, None, None]
        - 0.004 * (temp - 15.0)
        + drying[:, None, None]
        + rng.normal(0.0, 0.02, size=(nt, ny, nx))
    ).astype("float32")
    soil = np.clip(soil, 0.0, 1.0)

    ds = xr.Dataset(
        data_vars={
            "temperature": (
                ("time", "lat", "lon"),
                temp,
                {"units": "degC", "long_name": "daily mean 2m air temperature"},
            ),
            "soil_moisture": (
                ("time", "lat", "lon"),
                soil,
                {"units": "m3 m-3", "long_name": "surface volumetric soil moisture"},
            ),
        },
        coords={"time": time, "lat": lats, "lon": lons},
        attrs={
            "title": "FarmRisk.AI simulated daily climate grid",
            "source": "spatial_processor.generate_simulated_netcdf",
            "convention": "CF-1.8 (subset)",
            "created": datetime.now(timezone.utc).isoformat(),
        },
    )
    ds.to_netcdf(path)
    LOGGER.info("Wrote simulated NetCDF: %s (%d days, %d x %d grid)", path, nt, ny, nx)
    return path


# --------------------------------------------------------------------------- #
# Dataset opening & variable resolution
# --------------------------------------------------------------------------- #

def open_dataset(path: Path) -> xr.Dataset:
    """Open a NetCDF dataset with xarray and validate required coordinates."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NetCDF dataset not found: {path}")
    ds = xr.open_dataset(path)
    for coord in ("time", "lat", "lon"):
        if coord not in ds.coords and coord not in ds.dims:
            raise KeyError(f"Dataset is missing required coordinate '{coord}'")
    return ds


def _resolve_variable(ds: xr.Dataset, canonical: str) -> str:
    """Map a canonical engine variable name to the actual name in the dataset."""
    aliases = VARIABLE_ALIASES[canonical]
    for name in aliases:
        if name in ds.variables:
            return name
    raise KeyError(
        f"Could not find variable '{canonical}' (tried aliases {aliases}). "
        f"Available variables: {list(ds.data_vars)}"
    )


# --------------------------------------------------------------------------- #
# Point extraction
# --------------------------------------------------------------------------- #

@dataclass
class PointExtraction:
    """Structured result of a single-asset time-series extraction."""

    latitude_requested: float
    longitude_requested: float
    latitude_grid: float
    longitude_grid: float
    grid_offset_km: float
    times: pd.DatetimeIndex
    series: Dict[str, np.ndarray]
    units: Dict[str, str]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two points (basis-risk diagnostics)."""
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def extract_point_series(
    ds: xr.Dataset,
    latitude: float,
    longitude: float,
    *,
    variables: Iterable[str] = ("temperature", "soil_moisture"),
) -> PointExtraction:
    """Extract a daily time series at the grid cell nearest to (lat, lon).

    Nearest-neighbour selection is used deliberately: the distance between the
    requested asset location and the selected grid centroid is recorded as a
    first-order basis-risk diagnostic for the pricing layer.
    """
    sel = ds.sel(lat=latitude, lon=longitude, method="nearest")
    lat_grid = float(sel["lat"].values)
    lon_grid = float(sel["lon"].values)
    offset_km = _haversine_km(latitude, longitude, lat_grid, lon_grid)

    times = pd.to_datetime(ds["time"].values)
    series: Dict[str, np.ndarray] = {}
    units: Dict[str, str] = {}
    for canonical in variables:
        src_name = _resolve_variable(ds, canonical)
        arr = np.asarray(sel[src_name].values, dtype="float64")
        series[canonical] = arr
        units[canonical] = ds[src_name].attrs.get("units", "unknown")

    return PointExtraction(
        latitude_requested=float(latitude),
        longitude_requested=float(longitude),
        latitude_grid=lat_grid,
        longitude_grid=lon_grid,
        grid_offset_km=offset_km,
        times=times,
        series=series,
        units=units,
    )


# --------------------------------------------------------------------------- #
# Non-stationary summary statistics
# --------------------------------------------------------------------------- #

def _fit_linear_trend(
    t_years: np.ndarray,
    values: np.ndarray,
    day_of_year: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Deseasonalised least-squares slope (per year) and intercept, ignoring NaNs.

    A naive OLS fit on daily data is dominated by the annual seasonal cycle and
    is unstable over short records, which would mask the slow non-stationary
    climate signal the engine cares about. When ``day_of_year`` is supplied we
    first remove the day-of-year climatology (mean anomaly per calendar day),
    then fit the linear trend on the anomalies. This recovers the underlying
    drift rather than a seasonally aliased artefact.
    """
    mask = np.isfinite(values)
    if mask.sum() < 2:
        return float("nan"), float("nan")

    t = t_years[mask]
    v = values[mask].astype("float64")

    if day_of_year is not None:
        doy = day_of_year[mask]
        climatology = np.full(v.shape, np.nan)
        for d in np.unique(doy):
            sel = doy == d
            climatology[sel] = v[sel].mean()
        anomalies = v - climatology
        slope, intercept = np.polyfit(t, anomalies, deg=1)
        # Re-anchor the intercept onto the original (seasonal-mean) level so the
        # reported intercept stays interpretable in physical units.
        intercept += v.mean() - anomalies.mean()
        return float(slope), float(intercept)

    slope, intercept = np.polyfit(t, v, deg=1)
    return float(slope), float(intercept)


def summarise_series(
    extraction: PointExtraction,
    trend: TrendVector,
) -> Dict[str, dict]:
    """Compute per-variable summary stats plus observed and projected trends.

    Returns a nested dict keyed by variable. Each entry contains descriptive
    statistics, the *observed* linear trend fitted from the data, and the
    *forward-looking* non-stationary slope supplied by the trend vector. Both
    are reported so calibration can reconcile observed drift with the climate
    scenario rather than collapsing to a stationary historical mean.
    """
    t = extraction.times
    doy = t.dayofyear.to_numpy()
    t_years = t.year.to_numpy() + (doy - 1) / 365.25

    projected = trend.project(t_years)
    out: Dict[str, dict] = {}
    for var, values in extraction.series.items():
        obs_slope, obs_intercept = _fit_linear_trend(t_years, values, day_of_year=doy)
        proj_slope = {
            "temperature": trend.temperature_slope_per_year,
            "soil_moisture": trend.soil_moisture_slope_per_year,
        }.get(var, float("nan"))

        out[var] = {
            "units": extraction.units.get(var, "unknown"),
            "count": int(np.isfinite(values).sum()),
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else float("nan"),
            "min": float(np.nanmin(values)),
            "max": float(np.nanmax(values)),
            "p05": float(np.nanpercentile(values, 5)),
            "p95": float(np.nanpercentile(values, 95)),
            "observed_trend_per_year": obs_slope,
            "observed_intercept": obs_intercept,
            "projected_trend_per_year": proj_slope,
            "projected_anchor_year": trend.reference_year,
            "projected_total_shift_over_record": float(projected[var][-1] - projected[var][0])
            if var in projected else float("nan"),
        }
    return out


# --------------------------------------------------------------------------- #
# Output configuration array
# --------------------------------------------------------------------------- #

def build_output_config(
    extraction: PointExtraction,
    trend: TrendVector,
    *,
    source_path: Path,
    asset_id: Optional[str] = None,
    include_full_series: bool = True,
) -> dict:
    """Assemble the JSON-serialisable configuration array for one asset."""
    summary = summarise_series(extraction, trend)
    times_iso = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in extraction.times]

    config = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "asset_id": asset_id or f"asset_{extraction.latitude_requested:.4f}_{extraction.longitude_requested:.4f}",
        "source_netcdf": str(source_path),
        "location": {
            "latitude_requested": extraction.latitude_requested,
            "longitude_requested": extraction.longitude_requested,
            "latitude_grid": extraction.latitude_grid,
            "longitude_grid": extraction.longitude_grid,
            "grid_offset_km": round(extraction.grid_offset_km, 4),
            "basis_risk_note": "grid_offset_km quantifies first-order spatial basis risk vs. asset location",
        },
        "time_coverage": {
            "start": times_iso[0],
            "end": times_iso[-1],
            "n_days": len(times_iso),
        },
        "non_stationary_trend": asdict(trend),
        "variables": summary,
    }

    if include_full_series:
        config["series"] = {
            "time": times_iso,
            **{
                var: [None if not np.isfinite(v) else round(float(v), 4) for v in values]
                for var, values in extraction.series.items()
            },
        }

    return config


def save_config_json(config: dict, output_path: Path) -> Path:
    """Write the configuration array to JSON, creating parent dirs as needed."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)
    LOGGER.info("Wrote configuration array: %s", output_path)
    return output_path


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def process(
    latitude: float,
    longitude: float,
    *,
    netcdf_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    asset_id: Optional[str] = None,
    trend: Optional[TrendVector] = None,
    include_full_series: bool = True,
    create_if_missing: bool = True,
) -> Tuple[dict, Path]:
    """End-to-end ingestion for a single asset coordinate.

    Opens (or generates) the NetCDF grid, extracts the point series, builds the
    non-stationary configuration array, and persists it to data/ as JSON.
    """
    netcdf_path = Path(netcdf_path) if netcdf_path else DATA_DIR / "simulated_climate_grid.nc"
    trend = trend or TrendVector()

    if not netcdf_path.exists():
        if not create_if_missing:
            raise FileNotFoundError(f"NetCDF not found and create_if_missing=False: {netcdf_path}")
        LOGGER.info("NetCDF not found; generating simulated grid at %s", netcdf_path)
        generate_simulated_netcdf(netcdf_path)

    ds = open_dataset(netcdf_path)
    try:
        extraction = extract_point_series(ds, latitude, longitude)
        config = build_output_config(
            extraction,
            trend,
            source_path=netcdf_path,
            asset_id=asset_id,
            include_full_series=include_full_series,
        )
    finally:
        ds.close()

    if output_path is None:
        safe_id = config["asset_id"].replace("/", "_")
        output_path = DATA_DIR / f"{safe_id}_config.json"
    save_config_json(config, output_path)
    return config, Path(output_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FarmRisk.AI spatial ingestion: extract a point climate "
        "time series from a NetCDF grid and write a JSON config array."
    )
    p.add_argument("--lat", type=float, required=True, help="Asset latitude (decimal degrees)")
    p.add_argument("--lon", type=float, required=True, help="Asset longitude (decimal degrees)")
    p.add_argument("--netcdf", type=Path, default=None, help="Path to source NetCDF (generated if absent)")
    p.add_argument("--output", type=Path, default=None, help="Output JSON path (default: data/<asset_id>_config.json)")
    p.add_argument("--asset-id", type=str, default=None, help="Optional asset identifier")
    p.add_argument("--scenario", type=str, default="baseline-nonstationary", help="Climate scenario tag for the trend vector")
    p.add_argument("--temp-slope", type=float, default=0.03, help="Temperature trend, degC per year")
    p.add_argument("--sm-slope", type=float, default=-0.0008, help="Soil-moisture trend, fraction per year")
    p.add_argument("--ref-year", type=int, default=2020, help="Trend anchor year")
    p.add_argument("--no-series", action="store_true", help="Omit the full daily series from the JSON output")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable info-level logging")
    return p


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    trend = TrendVector(
        temperature_slope_per_year=args.temp_slope,
        soil_moisture_slope_per_year=args.sm_slope,
        reference_year=args.ref_year,
        scenario=args.scenario,
    )
    config, out_path = process(
        args.lat,
        args.lon,
        netcdf_path=args.netcdf,
        output_path=args.output,
        asset_id=args.asset_id,
        trend=trend,
        include_full_series=not args.no_series,
    )
    loc = config["location"]
    print(f"Asset: {config['asset_id']}")
    print(f"Grid cell: lat={loc['latitude_grid']}, lon={loc['longitude_grid']} "
          f"(basis offset {loc['grid_offset_km']} km)")
    print(f"Coverage: {config['time_coverage']['start']} -> {config['time_coverage']['end']} "
          f"({config['time_coverage']['n_days']} days)")
    for var, stats in config["variables"].items():
        print(f"  {var}: mean={stats['mean']:.3f} {stats['units']}, "
              f"observed trend={stats['observed_trend_per_year']:.5f}/yr, "
              f"projected trend={stats['projected_trend_per_year']:.5f}/yr")
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
