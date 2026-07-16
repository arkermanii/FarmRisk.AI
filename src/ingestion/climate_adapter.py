"""
FarmRisk.AI — Ingestion: ClimateData.ca / PCIC CanDCS Adapter (projected climate).

Ingests the Canadian Downscaled Climate Scenarios for CMIP6 (CanDCS-U6, the
BCCAQv2/QDM univariate product; and CanDCS-M6, the multivariate product) from the
ClimateData.ca / Pacific Climate Impacts Consortium (PCIC) delivery endpoints,
turns the downscaled grids into the engine's seasonal climate vectors, splices
them onto the observed ERA5-Land record with a quantile-consistency check, and
persists the forward-looking result under a dedicated provenance tag.

What this module produces
-------------------------
  * ``climate_indices_historical`` rows tagged ``data_source = 'ClimateData-CanDCS'``
    for the *projected* years (default 2025-2050). Observed ERA5-Land rows are
    never touched — the two provenances coexist under the table's natural key.
  * ``climate_isimip_parallel`` rows under a CanDCS-scoped ``gcm_model`` label
    (e.g. ``CanDCS6-SSP245``). The projected SSP world is the *factual* run and the
    observed-climate baseline is the *counterfactual*; their exceedance ratio is
    the ``attributable_risk_ratio`` loading. That table has no ``data_source``
    column, so provenance separation is enforced through the distinct
    ``gcm_model`` label instead (the delete/refresh is scoped to it, leaving the
    initializer's GFDL-ESM4 / UKESM1-0-LL rows intact).

Design principles (per FarmRisk.AI engine spec)
-----------------------------------------------
  * **Non-stationarity everywhere.** The projected series carries the CanDCS
    warming/drying signal directly; the ``NonStationaryTrend`` vector is derived
    from the chosen SSP pathway and is the hook through which localized IPCC/NGFS
    parameters enter. Splicing is *change-preserving* (QDM-style): the overlap
    bias is removed without flattening the projected trend.
  * **Provenance isolation.** Writes are scoped by ``data_source`` (indices) or by
    ``gcm_model`` (attribution), run under ``PRAGMA foreign_keys = ON`` inside a
    single rollback-on-error transaction, so no other source is ever disturbed.
  * **No placeholders.** Every path is implemented. When a real CanDCS NetCDF is
    absent and simulation is permitted, a deterministic physical simulator stands
    in (the same pattern as ``analytics/weather_extractor``) so the pipeline runs
    end-to-end without a downloaded grid.
  * **Never re-hit the portal inside a model-fit loop.** Network access is gated
    behind :class:`PortalCache` and only ever runs during the explicit ingest
    step (``--download``). Read/aggregate/fit paths are strictly cache-only: a
    cache miss raises :class:`PortalAccessError` telling the caller to run the
    ingest step first, rather than silently issuing an HTTP request.

Seasonal aggregation is delegated to
``analytics.weather_extractor.WeatherExtractor.aggregate_seasonal_metrics`` so the
projected indices are computed with *byte-identical* semantics to the observed
ones — a precondition for a meaningful quantile splice.

CLI
---
    # Explicit ingest (the ONLY place the network is touched). Omit --download to
    # run fully offline against the deterministic simulator.
    python -m src.ingestion.climate_adapter --db data/farmrisk.db \
        --scenario ssp245 --variant U6 --download

    # Offline / simulated projection (no portal access at all):
    python -m src.ingestion.climate_adapter --db data/farmrisk.db --scenario ssp245
"""

from __future__ import annotations

import argparse
import logging
import math
import shutil
import sqlite3
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Reuse the observed-side extractor so projected indices are aggregated with the
# exact same season windows, thresholds and formulas. Try the absolute package
# path first (``python -m src.ingestion.climate_adapter`` from the repo root),
# then fall back to a relative import.
try:  # pragma: no cover - import-path resolution
    from src.analytics.weather_extractor import (  # type: ignore
        FLOWERING_MONTHS,
        GridCellSeries,
        OVERWINTER_MONTHS,
        SEASON_MONTHS,
        WeatherExtractor,
    )
except ImportError:  # pragma: no cover
    from ..analytics.weather_extractor import (  # type: ignore
        FLOWERING_MONTHS,
        GridCellSeries,
        OVERWINTER_MONTHS,
        SEASON_MONTHS,
        WeatherExtractor,
    )

# --------------------------------------------------------------------------- #
# Paths, constants & logging
# --------------------------------------------------------------------------- #

# src/ingestion/climate_adapter.py  ->  repo root is two parents up.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"
# Downloaded NetCDF grids are cached here so the portal is hit at most once per
# (scenario, variant, percentile, cell). This directory IS the model-fit buffer.
DEFAULT_CACHE_DIR = DATA_DIR / "climate_cache"

LOGGER = logging.getLogger("farmrisk.ingestion.climate")

# Provenance tags. The projected tag is new; the observed tag matches the one
# written by analytics/weather_extractor.
PROJECTED_SOURCE = "ClimateData-CanDCS"
OBSERVED_SOURCE = "ERA5-Land"

# CanDCS ensemble facts (see docs/technical_blueprint.md §1.1): ~10 km grid, four
# SSPs, 26-model ensemble delivered as the 10th/50th/90th percentiles.
ENSEMBLE_SIZE = 26
ENSEMBLE_PERCENTILES: Tuple[int, ...] = (10, 50, 90)
PRIMARY_PERCENTILE = 50  # the median drives the written seasonal indices
SUPPORTED_SCENARIOS: Tuple[str, ...] = ("ssp126", "ssp245", "ssp370", "ssp585")
SUPPORTED_VARIANTS: Tuple[str, ...] = ("U6", "M6")  # BCCAQv2 vs multivariate

# Panel / projection windows. The observed ERA5-Land panel spans 2004-2024; the
# CanDCS overlap period is used to calibrate the splice, and projected rows are
# emitted for the future window only so provenance is cleanly separated by year.
OBSERVED_START_YEAR = 2004
OBSERVED_END_YEAR = 2024
OVERLAP_START_YEAR = 2004        # splice-calibration window (observed ∩ CanDCS)
OVERLAP_END_YEAR = 2024
FUTURE_START_YEAR = 2025
FUTURE_END_YEAR = 2050

# Quantiles at which observed and projected distributions are compared/corrected.
SPLICE_QUANTILES: Tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

# The seasonal-index columns produced for climate_indices_historical, split by
# the correction they tolerate. Integer counters are rounded and floored at 0
# after any quantile correction; floats are corrected continuously.
FLOAT_INDEX_COLS: Tuple[str, ...] = (
    "gdd_base0_c", "gdd_flowering_c", "total_precip_mm", "precip_anomaly_mm",
    "mean_soil_moisture_vol", "min_soil_moisture_vol", "spei_3month",
    "overwinter_min_temp_c",
)
COUNT_INDEX_COLS: Tuple[str, ...] = (
    "max_consecutive_dry_days", "frost_days", "heat_stress_days_gt30",
    "snow_cover_days",
)
SPLICE_INDEX_COLS: Tuple[str, ...] = FLOAT_INDEX_COLS + COUNT_INDEX_COLS

# Attribution constants (mirrors database_initializer's isimip semantics).
HAZARD_VARIABLE = "flowering_heat_stress_index"
HEAT_DESIGN_THRESHOLD = 8.0      # structural design index level for exceedance

# SSP → representative growing-season warming/drying slope (deg C, vol frac per
# year) relative to OVERLAP_END_YEAR. These are the localized IPCC pathway hooks;
# override via NonStationaryTrend when calibrated per county from the grid itself.
SSP_TREND: Dict[str, Tuple[float, float]] = {
    "ssp126": (0.018, -0.0004),
    "ssp245": (0.030, -0.0008),
    "ssp370": (0.045, -0.0013),
    "ssp585": (0.060, -0.0018),
}

# Default endpoint template. ClimateData.ca fronts the PCIC-produced CanDCS
# grids; the exact download path is deployment-specific, so the template is
# configurable. It is a *configuration* value, not a stubbed code path — the
# download logic below is fully implemented against whatever URL it resolves.
DEFAULT_URL_TEMPLATE = (
    "https://data.pacificclimate.org/data/candcs/{variant}/{scenario}/"
    "candcs_{variant}_{scenario}_p{percentile:02d}_{lat:.3f}_{lon:.3f}.nc"
)


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #

class PortalAccessError(RuntimeError):
    """Raised when projected data is needed but the portal cannot/​should not be hit.

    This is the guardrail that stops a model-fit loop from silently issuing HTTP
    requests: if a grid is not cached and downloads are disabled, the caller is
    told to run the explicit ingest step rather than the adapter reaching out to
    the network on their behalf.
    """


class SpliceConsistencyError(ValueError):
    """Raised when the observed↔projected overlap divergence exceeds the hard cap.

    Only raised in ``strict`` mode. In the default mode a large divergence is
    corrected (change-preserving quantile delta) and reported, not fatal.
    """


# --------------------------------------------------------------------------- #
# Configuration & diagnostics containers
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class NonStationaryTrend:
    """Forward-looking climate signal used by the projected simulator/splice.

    Slopes are per year relative to ``reference_year``. Derived from the SSP
    pathway by default (:func:`NonStationaryTrend.from_scenario`) but designed to
    be overridden with a per-county slope fitted from the real CanDCS grid.
    """
    warming_c_per_year: float
    drying_vol_per_year: float
    reference_year: int = OVERLAP_END_YEAR
    scenario: str = "ssp245"

    @classmethod
    def from_scenario(cls, scenario: str) -> "NonStationaryTrend":
        warming, drying = SSP_TREND[scenario]
        return cls(warming_c_per_year=warming, drying_vol_per_year=drying,
                   reference_year=OVERLAP_END_YEAR, scenario=scenario)


@dataclass(frozen=True)
class CanDCSConfig:
    """Which CanDCS product to ingest and where to get it."""
    scenario: str = "ssp245"
    variant: str = "U6"                       # 'U6' (BCCAQv2) or 'M6' (multivariate)
    percentiles: Tuple[int, ...] = ENSEMBLE_PERCENTILES
    future_start: int = FUTURE_START_YEAR
    future_end: int = FUTURE_END_YEAR
    overlap_start: int = OVERLAP_START_YEAR
    overlap_end: int = OVERLAP_END_YEAR
    url_template: str = DEFAULT_URL_TEMPLATE
    grid_label: str = "CanDCS ~10km (6x10km)"

    def __post_init__(self) -> None:
        if self.scenario not in SUPPORTED_SCENARIOS:
            raise ValueError(
                f"scenario must be one of {SUPPORTED_SCENARIOS}; got {self.scenario!r}"
            )
        if self.variant not in SUPPORTED_VARIANTS:
            raise ValueError(
                f"variant must be one of {SUPPORTED_VARIANTS}; got {self.variant!r}"
            )
        if PRIMARY_PERCENTILE not in self.percentiles:
            raise ValueError(
                f"percentiles must include the primary percentile {PRIMARY_PERCENTILE}"
            )

    @property
    def gcm_label(self) -> str:
        """Provenance label for climate_isimip_parallel rows from this product."""
        return f"CanDCS6-{self.scenario.upper()}"


@dataclass
class SpliceDiagnostic:
    """Per-column report of the observed↔projected quantile-consistency check."""
    column: str
    overlap_start: int
    overlap_end: int
    quantiles: Tuple[float, ...]
    observed_q: Tuple[float, ...]
    projected_q: Tuple[float, ...]
    divergence: Tuple[float, ...]          # projected_q - observed_q
    max_abs_divergence: float
    tolerance: float
    within_tolerance: bool
    correction: str                        # 'none' or 'quantile_delta'

    def to_dict(self) -> dict:
        return {
            "column": self.column,
            "overlap": f"{self.overlap_start}-{self.overlap_end}",
            "max_abs_divergence": round(self.max_abs_divergence, 4),
            "tolerance": self.tolerance,
            "within_tolerance": self.within_tolerance,
            "correction": self.correction,
        }


# --------------------------------------------------------------------------- #
# Portal cache — the ONLY place that touches the network
# --------------------------------------------------------------------------- #

class PortalCache:
    """Local NetCDF cache in front of the ClimateData.ca / PCIC endpoints.

    The cache enforces the "never re-hit the portal inside a fit loop" rule:

      * ``allow_download=False`` (the default, used by every read/fit path): a
        cache miss raises :class:`PortalAccessError`. No HTTP request is ever made.
      * ``allow_download=True`` (only the explicit ingest step): a cache miss
        triggers a single guarded download with retries/backoff, an atomic
        temp-then-rename write, and a non-empty-file check, after which the file
        is served from disk forever.
    """

    def __init__(
        self,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        allow_download: bool = False,
        url_template: str = DEFAULT_URL_TEMPLATE,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        backoff_base_s: float = 2.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.allow_download = bool(allow_download)
        self.url_template = url_template
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.backoff_base_s = float(backoff_base_s)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- deterministic cache keys ------------------------------------------- #

    def path_for(
        self, scenario: str, variant: str, percentile: int, lat: float, lon: float
    ) -> Path:
        """Deterministic cache filename for one (scenario, variant, pctile, cell)."""
        name = (
            f"candcs_{variant}_{scenario}_p{percentile:02d}"
            f"_{lat:.3f}_{lon:.3f}.nc"
        )
        return self.cache_dir / name

    def is_cached(
        self, scenario: str, variant: str, percentile: int, lat: float, lon: float
    ) -> bool:
        p = self.path_for(scenario, variant, percentile, lat, lon)
        return p.exists() and p.stat().st_size > 0

    # -- the gate ----------------------------------------------------------- #

    def get(
        self, scenario: str, variant: str, percentile: int, lat: float, lon: float
    ) -> Path:
        """Return a cached grid path, downloading only if explicitly permitted.

        Raises :class:`PortalAccessError` on a cache miss when downloads are
        disabled (the fit-loop guard) or when a permitted download fails.
        """
        dest = self.path_for(scenario, variant, percentile, lat, lon)
        if dest.exists() and dest.stat().st_size > 0:
            LOGGER.debug("Cache hit: %s", dest.name)
            return dest

        if not self.allow_download:
            raise PortalAccessError(
                f"CanDCS grid not cached ({dest.name}) and downloads are disabled. "
                "Run the ingest step with --download once; downstream/fit code must "
                "never trigger portal access."
            )

        url = self.url_template.format(
            variant=variant, scenario=scenario, percentile=percentile,
            lat=lat, lon=lon,
        )
        self._download(url, dest)
        return dest

    # -- guarded network I/O ------------------------------------------------ #

    def _download(self, url: str, dest: Path) -> None:
        """Download ``url`` to ``dest`` atomically with bounded retries/backoff."""
        LOGGER.info("Downloading CanDCS grid: %s", url)
        last_exc: Optional[BaseException] = None
        for attempt in range(1, self.max_retries + 1):
            tmp_fd, tmp_name = tempfile.mkstemp(
                suffix=".part", dir=str(self.cache_dir)
            )
            tmp_path = Path(tmp_name)
            try:
                # Close the low-level descriptor; we stream via urllib below.
                import os
                os.close(tmp_fd)
                req = urllib.request.Request(url, headers={"User-Agent": "FarmRisk.AI/1.0"})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    status = getattr(resp, "status", 200)
                    if status and status >= 400:
                        raise PortalAccessError(f"HTTP {status} for {url}")
                    with tmp_path.open("wb") as fh:
                        shutil.copyfileobj(resp, fh, length=1 << 20)
                if tmp_path.stat().st_size == 0:
                    raise PortalAccessError(f"Empty download from {url}")
                # Atomic publish: a partial file is never visible under dest.
                tmp_path.replace(dest)
                LOGGER.info("Cached %s (%d bytes).", dest.name, dest.stat().st_size)
                return
            except (urllib.error.URLError, urllib.error.HTTPError,
                    TimeoutError, PortalAccessError, OSError) as exc:
                last_exc = exc
                LOGGER.warning("Download attempt %d/%d failed: %s",
                               attempt, self.max_retries, exc)
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_s * (2 ** (attempt - 1)))
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

        raise PortalAccessError(
            f"Failed to download {url} after {self.max_retries} attempts: {last_exc}"
        )


# --------------------------------------------------------------------------- #
# Splicing helpers — quantile-consistency check & change-preserving correction
# --------------------------------------------------------------------------- #

def quantile_consistency_check(
    observed: np.ndarray,
    projected_overlap: np.ndarray,
    column: str,
    overlap_start: int,
    overlap_end: int,
    quantiles: Sequence[float] = SPLICE_QUANTILES,
    tolerance: Optional[float] = None,
) -> SpliceDiagnostic:
    """Compare observed vs projected quantiles over the overlap window.

    Rather than naively concatenating observed and projected records at the join,
    we verify the downscaled product reproduces the observed distribution over the
    overlap period. Divergence is measured per quantile; the tolerance defaults to
    a scale-aware value (a fraction of the observed inter-quantile range) so it is
    meaningful for both GDD (thousands) and SPEI (order 1).
    """
    obs = np.asarray(observed, dtype=float)
    proj = np.asarray(projected_overlap, dtype=float)
    obs = obs[~np.isnan(obs)]
    proj = proj[~np.isnan(proj)]
    qs = tuple(float(q) for q in quantiles)

    if obs.size == 0 or proj.size == 0:
        # Nothing to compare — treat as consistent, no correction possible.
        zeros = tuple(0.0 for _ in qs)
        return SpliceDiagnostic(
            column=column, overlap_start=overlap_start, overlap_end=overlap_end,
            quantiles=qs, observed_q=zeros, projected_q=zeros, divergence=zeros,
            max_abs_divergence=0.0, tolerance=float("inf"), within_tolerance=True,
            correction="none",
        )

    obs_q = tuple(float(np.quantile(obs, q)) for q in qs)
    proj_q = tuple(float(np.quantile(proj, q)) for q in qs)
    divergence = tuple(p - o for p, o in zip(proj_q, obs_q))
    max_abs = float(max(abs(d) for d in divergence))

    if tolerance is None:
        iqr = float(np.quantile(obs, 0.75) - np.quantile(obs, 0.25))
        tolerance = max(0.10 * iqr, 1e-6)  # 10% of the observed IQR, floored

    return SpliceDiagnostic(
        column=column, overlap_start=overlap_start, overlap_end=overlap_end,
        quantiles=qs, observed_q=obs_q, projected_q=proj_q, divergence=divergence,
        max_abs_divergence=max_abs, tolerance=float(tolerance),
        within_tolerance=max_abs <= tolerance,
        correction="none",  # decided by the splicer
    )


def apply_quantile_delta(
    future_values: np.ndarray,
    observed_overlap: np.ndarray,
    projected_overlap: np.ndarray,
    quantiles: Sequence[float] = SPLICE_QUANTILES,
) -> np.ndarray:
    """Change-preserving (QDM-style) additive correction of projected futures.

    For each future value we find its position in the projected-overlap
    distribution and add the observed-minus-projected quantile delta measured over
    the overlap period. Because the *same* overlap correction map is applied to
    every future value, the projected climate-change signal (the shift beyond the
    overlap) is preserved while the systematic overlap bias is removed.
    """
    fut = np.asarray(future_values, dtype=float)
    obs = np.asarray(observed_overlap, dtype=float)
    proj = np.asarray(projected_overlap, dtype=float)
    obs = obs[~np.isnan(obs)]
    proj = proj[~np.isnan(proj)]
    if obs.size == 0 or proj.size == 0:
        return fut

    qs = np.asarray(quantiles, dtype=float)
    obs_q = np.quantile(obs, qs)
    proj_q = np.quantile(proj, qs)
    delta_at_q = obs_q - proj_q  # additive correction per quantile level

    # Map each future value -> its cumulative probability in the projected-overlap
    # ECDF, then -> the correction delta at that probability. Monotone interp.
    proj_sorted = np.sort(proj)
    ecdf_p = (np.searchsorted(proj_sorted, fut, side="right")) / proj_sorted.size
    ecdf_p = np.clip(ecdf_p, 0.0, 1.0)
    correction = np.interp(ecdf_p, qs, delta_at_q)
    return fut + correction


# --------------------------------------------------------------------------- #
# GEV / attribution helpers
# --------------------------------------------------------------------------- #

def _fit_extreme_value(values: np.ndarray) -> Tuple[float, float, float]:
    """Fit a GEV to ``values``; return (shape_k, scale_lambda, location).

    Uses scipy's genextreme when available (lazy import), else a Gumbel
    method-of-moments fallback (shape k = 0). Both are sufficient for pricing the
    upper tail of the flowering heat-stress index.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size < 3 or np.ptp(v) == 0:
        loc = float(v.mean()) if v.size else 0.0
        return 0.0, max(float(v.std(ddof=0)) if v.size else 1.0, 1e-3), loc
    try:  # pragma: no cover - depends on env
        from scipy.stats import genextreme  # noqa: WPS433 (intentional lazy import)
        shape, loc, scale = genextreme.fit(v)
        # scipy's 'c' is the negative of the conventional GEV shape xi.
        return float(-shape), float(max(scale, 1e-6)), float(loc)
    except Exception:  # fall back to Gumbel via moments
        std = float(v.std(ddof=1))
        scale = max(std * math.sqrt(6.0) / math.pi, 1e-6)
        loc = float(v.mean()) - 0.5772156649 * scale  # Euler–Mascheroni
        return 0.0, scale, loc


def _gev_exceedance(threshold: float, shape_k: float, scale: float, loc: float) -> float:
    """P(X > threshold) for a GEV(shape=xi, scale, loc). Clipped to (1e-4, 0.999)."""
    scale = max(scale, 1e-6)
    z = (threshold - loc) / scale
    if abs(shape_k) < 1e-8:  # Gumbel limit
        cdf = math.exp(-math.exp(-z))
    else:
        base = 1.0 + shape_k * z
        if base <= 0:
            # Beyond the supported tail: exceedance is ~0 or ~1 by sign of shape.
            cdf = 1.0 if shape_k > 0 else 0.0
        else:
            cdf = math.exp(-(base ** (-1.0 / shape_k)))
    return float(np.clip(1.0 - cdf, 1e-4, 0.999))


# --------------------------------------------------------------------------- #
# ClimateDataAdapter
# --------------------------------------------------------------------------- #

class ClimateDataAdapter:
    """Ingest CanDCS projected climate, splice onto ERA5-Land, persist by provenance.

    Typical usage::

        cfg = CanDCSConfig(scenario="ssp245", variant="U6")
        adapter = ClimateDataAdapter(db_path="data/farmrisk.db", config=cfg,
                                     allow_download=True)   # ingest step only
        report = adapter.run()

    Read/fit consumers must construct with ``allow_download=False`` (the default)
    and rely on cached grids; a cache miss then raises :class:`PortalAccessError`.
    """

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        config: Optional[CanDCSConfig] = None,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        allow_download: bool = False,
        simulate_if_missing: bool = True,
        trend: Optional[NonStationaryTrend] = None,
        strict_splice: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found: {self.db_path}. Run database_initializer.py first."
            )
        self.config = config or CanDCSConfig()
        self.simulate_if_missing = bool(simulate_if_missing)
        self.strict_splice = bool(strict_splice)
        self.trend = trend or NonStationaryTrend.from_scenario(self.config.scenario)
        self.cache = PortalCache(
            cache_dir=cache_dir,
            allow_download=allow_download,
            url_template=self.config.url_template,
        )
        # Compose a WeatherExtractor purely to reuse its identical seasonal
        # aggregation over the projection window (observed↔projected parity).
        self._aggregator = WeatherExtractor(
            db_path=self.db_path,
            start_year=self.config.overlap_start,
            end_year=self.config.future_end,
        )
        self._dataset_cache: Dict[str, object] = {}

    # ------------------------------------------------------------------ #
    # 1. County anchors
    # ------------------------------------------------------------------ #

    def read_county_centroids(self) -> pd.DataFrame:
        """Read county anchors from spatial_units (the grid-slice points)."""
        with sqlite3.connect(str(self.db_path)) as conn:
            df = pd.read_sql(
                "SELECT unit_id, unit_code, county_name, centroid_lat, centroid_lon "
                "FROM spatial_units ORDER BY unit_id",
                conn,
            )
        if df.empty:
            raise RuntimeError("spatial_units is empty; run database_initializer.py first.")
        return df

    # ------------------------------------------------------------------ #
    # 2. Projected grid extraction (cache-gated; simulator fallback)
    # ------------------------------------------------------------------ #

    def extract_projected_series(
        self, lat: float, lon: float, percentile: int = PRIMARY_PERCENTILE
    ) -> GridCellSeries:
        """Daily projected series at one cell for one ensemble percentile.

        Cache-gated: :class:`PortalCache` either serves a cached NetCDF or (only
        during the ingest step) downloads it. If the grid is absent and
        ``simulate_if_missing`` is set, a deterministic physical simulator stands
        in so the pipeline runs offline; otherwise the underlying
        :class:`PortalAccessError` propagates.
        """
        try:
            path = self.cache.get(
                self.config.scenario, self.config.variant, percentile, lat, lon
            )
            return self._extract_real(path, lat, lon, percentile)
        except PortalAccessError:
            if self.simulate_if_missing:
                LOGGER.warning(
                    "CanDCS grid unavailable for p%02d at (%.3f, %.3f); simulating "
                    "projected series (offline mode).", percentile, lat, lon,
                )
                return self._simulate_projected_series(lat, lon, percentile)
            raise

    def _extract_real(
        self, path: Path, lat: float, lon: float, percentile: int
    ) -> GridCellSeries:
        """Nearest-neighbour point slice from a cached CanDCS NetCDF."""
        try:
            import xarray as xr  # noqa: WPS433 (intentional lazy import)
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "xarray is required to read a cached CanDCS grid. Install it, or "
                "run with --simulate to use the offline simulator."
            ) from exc

        key = str(path)
        ds = self._dataset_cache.get(key)
        if ds is None:
            LOGGER.info("Opening cached CanDCS grid: %s", path.name)
            ds = xr.open_dataset(path)
            self._dataset_cache[key] = ds

        lat_name = next((c for c in ("lat", "latitude", "y") if c in ds.coords), "lat")
        lon_name = next((c for c in ("lon", "longitude", "x") if c in ds.coords), "lon")
        point = ds.sel({lat_name: lat, lon_name: lon}, method="nearest")
        point = point.sel(
            time=slice(f"{self.config.overlap_start}-01-01", f"{self.config.future_end}-12-31")
        )

        # Record first-order spatial basis risk (grid cell vs asset centroid).
        grid_lat = float(point[lat_name].values)
        grid_lon = float(point[lon_name].values)
        offset_km = _haversine_km(lat, lon, grid_lat, grid_lon)

        def _pick(names: Tuple[str, ...]):
            return next((n for n in names if n in point.variables), None)

        t_var = _pick(("tas", "t2m", "tasmean", "temperature", "air_temperature"))
        tx_var = _pick(("tasmax", "tmax", "mx2t"))
        tn_var = _pick(("tasmin", "tmin", "mn2t"))
        sm_var = _pick(("mrsos", "swvl1", "soil_moisture", "sm"))
        pr_var = _pick(("pr", "tp", "precip", "precipitation"))
        if t_var is None and not (tx_var and tn_var):
            raise KeyError(f"No temperature field in {list(point.variables)}")

        df = pd.DataFrame({"date": pd.to_datetime(point["time"].values)})
        if t_var is not None:
            t = point[t_var].values.astype(float)
            df["t2m_c"] = t - 273.15 if np.nanmean(t) > 200 else t
        else:  # derive mean from max/min
            tx = point[tx_var].values.astype(float)
            tn = point[tn_var].values.astype(float)
            tx = tx - 273.15 if np.nanmean(tx) > 200 else tx
            tn = tn - 273.15 if np.nanmean(tn) > 200 else tn
            df["t2m_c"] = (tx + tn) / 2.0
        if tx_var is not None:
            tx = point[tx_var].values.astype(float)
            df["t2m_max_c"] = tx - 273.15 if np.nanmean(tx) > 200 else tx
        else:
            df["t2m_max_c"] = df["t2m_c"] + 6.0
        if tn_var is not None:
            tn = point[tn_var].values.astype(float)
            df["t2m_min_c"] = tn - 273.15 if np.nanmean(tn) > 200 else tn
        else:
            df["t2m_min_c"] = df["t2m_c"] - 6.0

        df["soil_moisture_vol"] = (
            point[sm_var].values.astype(float) if sm_var else np.nan
        )
        if pr_var is not None:
            pr = point[pr_var].values.astype(float)
            # CanDCS precipitation may be a flux (kg m-2 s-1) or mm/day; normalise.
            if np.nanmax(pr) < 1e-2:
                pr = pr * 86400.0          # kg m-2 s-1 -> mm/day
            elif np.nanmax(pr) < 1.0:
                pr = pr * 1000.0           # m -> mm
            df["precip_mm"] = pr
        else:
            df["precip_mm"] = np.nan

        LOGGER.info(
            "Extracted %d projected days at (%.3f, %.3f) p%02d; grid offset %.2f km.",
            len(df), lat, lon, percentile, offset_km,
        )
        return GridCellSeries(lat=lat, lon=lon, frame=df, source=PROJECTED_SOURCE)

    def _simulate_projected_series(
        self, lat: float, lon: float, percentile: int
    ) -> GridCellSeries:
        """Deterministic projected simulator (offline / no-grid fallback).

        Builds a daily series over overlap+future years with the SSP warming/drying
        trend baked in. The percentile shifts the whole distribution (P90 warmer &
        drier than P10) so the ensemble band is representable. Seeded by cell +
        percentile so runs are reproducible.
        """
        cfg = self.config
        seed = (int(abs(lat) * 1000) * 100003 + int(abs(lon) * 1000)) * 101 + percentile
        rng = np.random.default_rng(seed)
        dates = pd.date_range(
            f"{cfg.overlap_start}-01-01", f"{cfg.future_end}-12-31", freq="D"
        )
        doy = dates.dayofyear.to_numpy()
        years = dates.year.to_numpy()
        k = years - self.trend.reference_year  # non-stationary clock (can be < 0)

        # Percentile spread: map {10,50,90} -> {-1, 0, +1} sigma-ish shift.
        pctl_shift = {10: -1.0, 50: 0.0, 90: 1.0}.get(percentile, 0.0)

        seasonal = -9.5 * np.cos(2 * np.pi * (doy - 15) / 365.25)
        lat_offset = (44.0 - lat) * 1.6
        warming = self.trend.warming_c_per_year * k
        noise = rng.normal(0.0, 3.0, size=len(dates))
        t2m_c = 8.0 + lat_offset + seasonal + warming + 0.8 * pctl_shift + noise

        diurnal_half = np.clip(
            6.5 + 1.5 * np.sin(2 * np.pi * (doy - 80) / 365.25)
            + rng.normal(0, 1.0, len(dates)),
            3.0, 10.0,
        )
        t2m_max_c = t2m_c + diurnal_half
        t2m_min_c = t2m_c - diurnal_half

        sm_season = 0.30 + 0.04 * np.cos(2 * np.pi * (doy - 30) / 365.25)
        sm = (sm_season + self.trend.drying_vol_per_year * k
              - 0.0015 * noise - 0.02 * pctl_shift)
        soil_moisture_vol = np.clip(sm + rng.normal(0, 0.01, len(dates)), 0.05, 0.45)

        wet = rng.random(len(dates)) < (0.34 - 0.02 * pctl_shift)
        amount = rng.gamma(shape=1.4, scale=6.0, size=len(dates))
        precip_mm = np.clip(np.where(wet, amount, 0.0), 0.0, None)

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
        return GridCellSeries(lat=lat, lon=lon, frame=df, source="SIMULATED-CanDCS")

    # ------------------------------------------------------------------ #
    # 3. Projected seasonal indices (reuse observed-side aggregation)
    # ------------------------------------------------------------------ #

    def build_projected_indices(self, lat: float, lon: float) -> pd.DataFrame:
        """Aggregate the P50 projected daily series into seasonal index vectors.

        The median-ensemble series drives the written indices; the P10/P90 band is
        used separately for the attribution spread. Aggregation is delegated to
        WeatherExtractor so the columns and formulas match the observed rows
        exactly — the precondition for a valid quantile splice.
        """
        series = self.extract_projected_series(lat, lon, PRIMARY_PERCENTILE)
        indices = self._aggregator.aggregate_seasonal_metrics(series)
        indices["data_source"] = PROJECTED_SOURCE
        return indices

    def _read_observed_indices(self, conn: sqlite3.Connection, unit_id: int) -> pd.DataFrame:
        """Read the observed ERA5-Land seasonal indices for one unit (overlap calib)."""
        return pd.read_sql(
            "SELECT * FROM climate_indices_historical "
            "WHERE unit_id = ? AND data_source = ? ORDER BY crop_year",
            conn, params=(unit_id, OBSERVED_SOURCE),
        )

    # ------------------------------------------------------------------ #
    # 4. Splice observed (ERA5-Land) ↔ projected (CanDCS)
    # ------------------------------------------------------------------ #

    def splice_unit(
        self,
        unit_id: int,
        observed_indices: pd.DataFrame,
        projected_indices: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, List[SpliceDiagnostic]]:
        """Return future-year projected rows, quantile-corrected against observed.

        For each seasonal-index column we (1) run a quantile-consistency check over
        the overlap window, and (2) if the overlap divergence exceeds tolerance,
        apply a change-preserving quantile-delta correction to the future values.
        Only the future window (``future_start..future_end``) is returned — the
        observed years remain owned by the ERA5-Land provenance.
        """
        cfg = self.config
        diagnostics: List[SpliceDiagnostic] = []

        proj = projected_indices.copy()
        proj_overlap = proj[proj["crop_year"].between(cfg.overlap_start, cfg.overlap_end)]
        future = proj[proj["crop_year"].between(cfg.future_start, cfg.future_end)].copy()
        if future.empty:
            return future, diagnostics

        obs_overlap = observed_indices[
            observed_indices["crop_year"].between(cfg.overlap_start, cfg.overlap_end)
        ]

        for col in SPLICE_INDEX_COLS:
            if col not in future.columns or col not in obs_overlap.columns:
                continue
            obs_vals = obs_overlap[col].to_numpy(dtype=float)
            proj_vals = proj_overlap[col].to_numpy(dtype=float)

            diag = quantile_consistency_check(
                obs_vals, proj_vals, column=col,
                overlap_start=cfg.overlap_start, overlap_end=cfg.overlap_end,
            )

            if not diag.within_tolerance:
                if self.strict_splice:
                    raise SpliceConsistencyError(
                        f"unit {unit_id} column '{col}': overlap divergence "
                        f"{diag.max_abs_divergence:.4f} exceeds tolerance "
                        f"{diag.tolerance:.4f} (strict mode)."
                    )
                corrected = apply_quantile_delta(
                    future[col].to_numpy(dtype=float), obs_vals, proj_vals,
                )
                if col in COUNT_INDEX_COLS:
                    corrected = np.clip(np.round(corrected), 0, None)
                future[col] = corrected
                diag.correction = "quantile_delta"

            diagnostics.append(diag)

        # Preserve integer typing for count columns after correction.
        for col in COUNT_INDEX_COLS:
            if col in future.columns:
                future[col] = future[col].round().astype(int)

        future["unit_id"] = unit_id
        future["data_source"] = PROJECTED_SOURCE
        return future, diagnostics

    # ------------------------------------------------------------------ #
    # 5. Attribution rows for climate_isimip_parallel
    # ------------------------------------------------------------------ #

    def build_attribution(
        self,
        unit_id: int,
        observed_indices: pd.DataFrame,
        future_indices: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build factual/counterfactual flowering-heat-stress attribution rows.

        Factual  = projected SSP future distribution of the heat-stress index.
        Counterfactual = observed-climate baseline (the overlap distribution).
        A GEV is fitted to each; per future crop-year we emit a matched pair whose
        exceedance ratio is the ``attributable_risk_ratio`` pricing loading. Rows
        are labelled with the CanDCS-scoped ``gcm_model`` so they never collide
        with the initializer's ISIMIP rows.
        """
        cfg = self.config
        col = "heat_stress_days_gt30"  # the flowering-heat-stress index proxy
        obs_overlap = observed_indices[
            observed_indices["crop_year"].between(cfg.overlap_start, cfg.overlap_end)
        ]
        fut = future_indices.sort_values("crop_year")
        if fut.empty or col not in fut.columns or col not in obs_overlap.columns:
            return pd.DataFrame()

        factual_vals = fut[col].to_numpy(dtype=float)
        counter_vals = obs_overlap[col].to_numpy(dtype=float)

        f_shape, f_scale, f_loc = _fit_extreme_value(factual_vals)
        c_shape, c_scale, c_loc = _fit_extreme_value(counter_vals)

        f_exceed = _gev_exceedance(HEAT_DESIGN_THRESHOLD, f_shape, f_scale, f_loc)
        c_exceed = _gev_exceedance(HEAT_DESIGN_THRESHOLD, c_shape, c_scale, c_loc)
        risk_ratio = float(np.clip(f_exceed / max(c_exceed, 1e-6), 0.1, 50.0))

        rows: List[dict] = []
        for _, r in fut.iterrows():
            year = int(r["crop_year"])
            warming = self.trend.warming_c_per_year * (year - self.trend.reference_year)
            for scenario, pathway, hazard_val, shape_k, scale, exceed, applied_w in (
                ("factual", cfg.scenario, float(r[col]), f_shape, f_scale, f_exceed, warming),
                ("counterfactual", "counterclim", float(np.nanmean(counter_vals)),
                 c_shape, c_scale, c_exceed, 0.0),
            ):
                rows.append(
                    {
                        "unit_id": unit_id,
                        "crop_year": year,
                        "gcm_model": cfg.gcm_label,
                        "isimip_scenario": scenario,
                        "forcing_pathway": pathway,
                        "hazard_variable": HAZARD_VARIABLE,
                        "hazard_value": round(hazard_val, 3),
                        "return_period_yr": round(1.0 / exceed, 2),
                        "exceedance_prob": round(exceed, 5),
                        "warming_signal_c": round(applied_w, 3),
                        "attributable_risk_ratio": round(risk_ratio, 3),
                        "gev_shape_k": round(shape_k, 4),
                        "gev_scale_lambda": round(scale, 4),
                    }
                )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # 6. Provenance-scoped, transactional writes
    # ------------------------------------------------------------------ #

    def _write_indices(self, conn: sqlite3.Connection, df: pd.DataFrame) -> int:
        """Write projected indices, replacing only prior ClimateData-CanDCS rows.

        Scoped to BOTH the future window AND ``data_source = 'ClimateData-CanDCS'``
        so ERA5-Land and MOCK rows are never disturbed; runs inside the caller's
        transaction with a foreign-key check.
        """
        cols = [
            "unit_id", "crop_year", "gdd_base0_c", "gdd_flowering_c",
            "total_precip_mm", "precip_anomaly_mm", "max_consecutive_dry_days",
            "frost_days", "heat_stress_days_gt30", "mean_soil_moisture_vol",
            "min_soil_moisture_vol", "spei_3month", "overwinter_min_temp_c",
            "snow_cover_days", "data_source",
        ]
        payload = df[cols].copy()
        deleted = conn.execute(
            "DELETE FROM climate_indices_historical "
            "WHERE crop_year BETWEEN ? AND ? AND data_source = ?",
            (self.config.future_start, self.config.future_end, PROJECTED_SOURCE),
        ).rowcount
        LOGGER.info("Cleared %d prior '%s' index rows (%d-%d window).",
                    deleted, PROJECTED_SOURCE, self.config.future_start, self.config.future_end)
        payload.to_sql("climate_indices_historical", conn, if_exists="append", index=False)
        return len(payload)

    def _write_attribution(self, conn: sqlite3.Connection, df: pd.DataFrame) -> int:
        """Write attribution rows, replacing only this CanDCS gcm_model's rows."""
        if df.empty:
            return 0
        deleted = conn.execute(
            "DELETE FROM climate_isimip_parallel WHERE gcm_model = ?",
            (self.config.gcm_label,),
        ).rowcount
        LOGGER.info("Cleared %d prior '%s' attribution rows.", deleted, self.config.gcm_label)
        df.to_sql("climate_isimip_parallel", conn, if_exists="append", index=False)
        return len(df)

    # ------------------------------------------------------------------ #
    # 7. Orchestration
    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """Full ingest: extract → splice → attribute → persist. Returns a report."""
        LOGGER.info(
            "=== CanDCS ingest started (scenario=%s variant=%s download=%s) ===",
            self.config.scenario, self.config.variant, self.cache.allow_download,
        )
        centroids = self.read_county_centroids()

        all_future: List[pd.DataFrame] = []
        all_attr: List[pd.DataFrame] = []
        all_diags: List[dict] = []

        with sqlite3.connect(str(self.db_path)) as conn:
            for row in centroids.itertuples(index=False):
                observed = self._read_observed_indices(conn, row.unit_id)
                if observed.empty:
                    LOGGER.warning(
                        "No ERA5-Land indices for %s (unit_id=%d); run "
                        "weather_extractor first. Skipping unit.",
                        row.county_name, row.unit_id,
                    )
                    continue
                projected = self.build_projected_indices(
                    row.centroid_lat, row.centroid_lon
                )
                future, diags = self.splice_unit(row.unit_id, observed, projected)
                if future.empty:
                    continue
                attribution = self.build_attribution(row.unit_id, observed, future)
                all_future.append(future)
                if not attribution.empty:
                    all_attr.append(attribution)
                all_diags.extend(d.to_dict() for d in diags)
                LOGGER.info("Spliced %s: %d projected years, %d corrected columns.",
                            row.county_name, len(future),
                            sum(1 for d in diags if d.correction != "none"))

        if not all_future:
            raise RuntimeError(
                "No projected indices produced. Ensure ERA5-Land observed rows "
                "exist (run weather_extractor) and CanDCS grids are cached or "
                "simulation is enabled."
            )

        future_df = pd.concat(all_future, ignore_index=True)
        attr_df = pd.concat(all_attr, ignore_index=True) if all_attr else pd.DataFrame()

        # Single transaction across both tables; any FK violation rolls back all.
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                n_idx = self._write_indices(conn, future_df)
                n_attr = self._write_attribution(conn, attr_df)
                violations = conn.execute("PRAGMA foreign_key_check").fetchall()
                if violations:
                    raise sqlite3.IntegrityError(f"Foreign key violations: {violations}")
        except Exception:
            LOGGER.exception("Write failed; transaction rolled back, DB unchanged.")
            raise
        finally:
            conn.close()

        report = {
            "scenario": self.config.scenario,
            "variant": self.config.variant,
            "gcm_label": self.config.gcm_label,
            "provenance_indices": PROJECTED_SOURCE,
            "future_window": [self.config.future_start, self.config.future_end],
            "index_rows_written": n_idx,
            "attribution_rows_written": n_attr,
            "columns_corrected": sum(1 for d in all_diags if d["correction"] != "none"),
            "splice_diagnostics": all_diags,
        }
        LOGGER.info("=== CanDCS ingest complete: %d index rows, %d attribution rows ===",
                    n_idx, n_attr)
        return report


# --------------------------------------------------------------------------- #
# Small geo helper
# --------------------------------------------------------------------------- #

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km (first-order spatial basis-risk quantity)."""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2)
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ingest CanDCS (ClimateData.ca/PCIC) projected climate, splice "
        "onto ERA5-Land, and write provenance-scoped rows to the FarmRisk DB."
    )
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH,
                   help=f"SQLite database path (default: {DEFAULT_DB_PATH}).")
    p.add_argument("--scenario", choices=SUPPORTED_SCENARIOS, default="ssp245",
                   help="SSP emissions scenario (default: ssp245).")
    p.add_argument("--variant", choices=SUPPORTED_VARIANTS, default="U6",
                   help="CanDCS product: U6 (BCCAQv2) or M6 (multivariate).")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR,
                   help=f"NetCDF cache directory (default: {DEFAULT_CACHE_DIR}).")
    p.add_argument("--download", action="store_true",
                   help="Permit portal downloads (the ONLY mode that hits the network).")
    p.add_argument("--no-simulate", action="store_true",
                   help="Disable the offline simulator; require cached/real grids.")
    p.add_argument("--strict-splice", action="store_true",
                   help="Fail if overlap divergence exceeds tolerance (else correct).")
    p.add_argument("--future-start", type=int, default=FUTURE_START_YEAR)
    p.add_argument("--future-end", type=int, default=FUTURE_END_YEAR)
    p.add_argument("--quiet", action="store_true", help="Suppress INFO logs.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        config = CanDCSConfig(
            scenario=args.scenario, variant=args.variant,
            future_start=args.future_start, future_end=args.future_end,
        )
        adapter = ClimateDataAdapter(
            db_path=args.db, config=config, cache_dir=args.cache_dir,
            allow_download=args.download,
            simulate_if_missing=not args.no_simulate,
            strict_splice=args.strict_splice,
        )
        report = adapter.run()
    except (FileNotFoundError, ValueError, KeyError, RuntimeError,
            ImportError, PortalAccessError) as exc:
        LOGGER.error("CanDCS ingest aborted: %s", exc)
        return 1

    print(f"\nFarmRisk.AI — CanDCS ingest ({report['scenario']} / {report['variant']})")
    print(f"  Indices      : {report['index_rows_written']} rows "
          f"[{report['provenance_indices']}], "
          f"years {report['future_window'][0]}-{report['future_window'][1]}")
    print(f"  Attribution  : {report['attribution_rows_written']} rows "
          f"[gcm_model={report['gcm_label']}]")
    print(f"  Splice       : {report['columns_corrected']} column(s) quantile-corrected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
