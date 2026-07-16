# FarmRisk.AI — Parametric Platform Architecture & Actuarial Foundation

**Product:** Parametric weather insurance for Ontario winter wheat
**Stack:** Python / FastAPI · React / Next.js · PostGIS · xarray + numpy
**Audience:** Engineering & quantitative underwriting team
**Status:** Production architecture spec · extends the in-repo parametric spine (`src/engine`, `src/analytics`, `docs/technical_blueprint.md`, `docs/data_dictionary.md`)
**Date:** 2026-07-06

---

## 0. Where this sits relative to what already exists

The repository already ships a working parametric core: a GDD-gated, non-linearly compounding biological damage engine (`src/engine/biological_engine.py`), a detrended non-stationary risk baseliner (`src/analytics/risk_analyzer.py`), a CanDCS/ERA5-Land climate adapter with change-preserving splicing (`src/ingestion/climate_adapter.py`), and a SQLite star schema rooted on `spatial_units` with an `active_contracts` parametric structure (`trigger_threshold`, `exit_threshold`, `tick_value_cad`, `max_payout_cad`, `basis_risk_score`).

This document specifies the **productionization** of that core against the target stack. Three deltas define the work:

1. **Storage:** migrate the SQLite star schema to **PostGIS**, promoting `spatial_units` from a centroid pair to true `geometry` field polygons and adding a partitioned time-series linkage.
2. **Compute:** wrap the engine in a **FastAPI** pricing service with an xarray-based hazard-fitting layer that turns gridded weather into a fitted trigger distribution and a Monte-Carlo pure premium.
3. **Interface:** a **Next.js** dashboard where a grower draws a field, supplies four exposure inputs, and receives an instant quote.

Two invariants from the project profile carry through unchanged and are load-bearing: **non-stationarity** (never a naive historical mean; always a forward trend hook) and **provenance isolation** (never mix `data_source` values inside a fit or a price).

The four pillars below follow the order you requested. Pillar 1 (risk engine + actuarial pricing) is treated at the greatest depth.

---

## Pillar 1 — Risk Engine Logic

The engine has one job: convert gridded weather into a **defensible price**. That decomposes into four stages, each a separable module under `src/`:

```
 ERA5 / station / CanDCS grid        ──►  src/ingestion   (xarray)
        │  seasonal index vector
        ▼
 Trigger distribution fit (POT/GEV)  ──►  src/engine      (numpy/scipy)
        │  F(index), exceedance p(threshold)
        ▼
 Joint peril copula                  ──►  src/engine      (copula)
        │  correlated multi-peril draws
        ▼
 Non-stationary Monte-Carlo pricer   ──►  src/pricing     (actuarial)
        │  pure premium → loaded premium → rate on line
        ▼
 active_contracts row + basis_risk_score
```

### 1.1 Ingestion — from gridded weather to a seasonal index vector (`xarray`)

The physical inputs are gridded and multi-dimensional, which is exactly what `xarray` exists for. Two source classes:

- **ERA5 / ERA5-Land** — the observed reanalysis backbone, a `(time, latitude, longitude)` NetCDF cube of hourly/daily 2 m temperature, total precipitation, snow depth and volumetric soil moisture at ~9–31 km. This is the calibration truth.
- **Ontario ground stations** — ECCC hourly climate stations (Environment and Climate Change Canada) as irregular point series. These are higher-fidelity but sparse; they are used both to bias-correct ERA5 locally and, at settlement time, as the audited index measurement (see Pillar 3).

The ingestion contract is: **reduce a weather cube to a per-`(unit_id, crop_year)` seasonal index vector**, area-weighted over the field polygon, in metric units, tagged with `data_source`. The winter-wheat perils we index (already named in the schema) are flowering heat stress (`heat_stress_days_gt30`), autumn/spring drought (`spei_3month`, `max_consecutive_dry_days`, `min_soil_moisture_vol`), and **winterkill** — extreme cold without snow insulation (`overwinter_min_temp_c` gated by `snow_cover_days`), which is the peril most specific to Ontario winter wheat.

```python
# src/ingestion/index_extractor.py
"""Reduce an ERA5/ERA5-Land NetCDF cube to FarmRisk seasonal index vectors.

Every index is computed on an area-weighted clip of the cube against the
insured field polygon, so the number the price is built on is the number the
farmer's ground actually experienced — the first line of defence against basis
risk (Pillar 4).
"""
from __future__ import annotations

import numpy as np
import xarray as xr
import geopandas as gpd
from shapely.geometry import mapping


# Winter-wheat crop calendar for southern Ontario, expressed as (month, day)
# anchors. The autumn-establishment and over-winter windows are the ones that
# make this a *winter* wheat product rather than a generic spring-crop product.
SEASON_WINDOWS = {
    "establishment": ((9, 15), (11, 15)),   # autumn drought / stand failure
    "overwinter":    ((12, 1), (3, 15)),    # winterkill (cold w/o snow cover)
    "flowering":     ((5, 20), (6, 30)),    # heat-stress index basis
}


def clip_to_field(cube: xr.Dataset, field: gpd.GeoDataFrame) -> xr.Dataset:
    """Area-weight the gridded cube onto a single field polygon.

    Uses latitude-cosine cell areas as weights so high-latitude cells are not
    over-counted, and masks to the polygon interior. Returns a cube with the
    spatial dims collapsed to a single field-mean series.
    """
    cube = cube.rio.write_crs("EPSG:4326") if not cube.rio.crs else cube
    clipped = cube.rio.clip(
        [mapping(field.geometry.iloc[0])], field.crs, drop=True, all_touched=True
    )
    weights = np.cos(np.deg2rad(clipped["latitude"]))
    weights = weights / weights.sum()
    return clipped.weighted(weights).mean(dim=["latitude", "longitude"])


def _window_slice(series: xr.DataArray, crop_year: int, window: str) -> xr.DataArray:
    (m0, d0), (m1, d1) = SEASON_WINDOWS[window]
    # Over-winter and establishment windows straddle the calendar boundary;
    # anchor them to the crop year of *harvest* (winter wheat sown in year-1).
    start_year = crop_year - 1 if window in ("establishment", "overwinter") else crop_year
    end_year = crop_year if window != "establishment" else crop_year - 1
    start = np.datetime64(f"{start_year}-{m0:02d}-{d0:02d}")
    end = np.datetime64(f"{end_year if window=='establishment' else crop_year}-{m1:02d}-{d1:02d}")
    return series.sel(time=slice(start, end))


def extract_indices(cube: xr.Dataset, field: gpd.GeoDataFrame,
                    crop_year: int) -> dict[str, float]:
    """Return the FarmRisk seasonal index vector for one field-year."""
    fld = clip_to_field(cube, field)

    t2m = fld["t2m"] - 273.15            # K -> C
    tp = fld["tp"] * 1000.0              # m -> mm (daily accumulation)
    snow = fld["sde"]                    # snow depth, m
    swvl = fld["swvl1"]                  # volumetric soil moisture, m3/m3

    daily_tmax = t2m.resample(time="1D").max()
    daily_tmin = t2m.resample(time="1D").min()
    daily_precip = tp.resample(time="1D").sum()

    # --- Flowering heat stress: the parametric index basis -----------------
    flower_tmax = _window_slice(daily_tmax, crop_year, "flowering")
    heat_stress_days = float((flower_tmax > 30.0).sum())

    # --- Winterkill: coldest over-winter temp, and cold-without-snow days ---
    ow_tmin = _window_slice(daily_tmin, crop_year, "overwinter")
    ow_snow = _window_slice(snow.resample(time="1D").mean(), crop_year, "overwinter")
    overwinter_min_temp = float(ow_tmin.min())
    # The compound Ontario peril: hard freeze on bare (uninsulated) ground.
    cold_without_snow = float(((ow_tmin < -15.0) & (ow_snow < 0.03)).sum())

    # --- Autumn drought: longest dry spell in establishment window ---------
    est_precip = _window_slice(daily_precip, crop_year, "establishment")
    dry = (est_precip < 1.0).astype(int).values
    max_consecutive_dry = int(_longest_run(dry))
    est_soil_min = float(_window_slice(swvl.resample(time="1D").mean(),
                                       crop_year, "establishment").min())

    return {
        "crop_year": crop_year,
        "heat_stress_days_gt30": heat_stress_days,
        "overwinter_min_temp_c": overwinter_min_temp,
        "cold_without_snow_days": cold_without_snow,
        "max_consecutive_dry_days": max_consecutive_dry,
        "min_soil_moisture_vol": est_soil_min,
    }


def _longest_run(mask: np.ndarray) -> int:
    """Longest run of 1s in a 0/1 array (vectorised)."""
    if mask.size == 0:
        return 0
    # Boundaries where the value changes; run lengths between them.
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask, [0]))))
    runs = idx[1::2] - idx[::2]
    return int(runs.max()) if runs.size else 0
```

Two engineering rules govern this layer. First, **cache raw grids as NetCDF locally and never re-hit the source inside a fit loop** — the `PortalCache` pattern already used in `climate_adapter.py`. Second, **area-weight against the actual polygon**, not the centroid: centroid extraction is the single largest avoidable source of spatial basis risk, and we have the geometry, so we use it.

### 1.2 The trigger event distribution — Peaks-Over-Threshold, not Gaussian

A parametric contract pays on the **tail** of an index, so the whole price is a statement about tail probability. Fitting a Normal or even a lognormal to the body and reading its tail is a classic underwriting error: it systematically understates the probability of the extreme events that actually trigger payouts. The correct tool is **Extreme Value Theory**, in one of two equivalent framings:

- **Block maxima → GEV.** Take the seasonal maximum (e.g. peak flowering heat-stress-day count per year) and fit a Generalized Extreme Value distribution. This is the framing the existing schema already anticipates — `climate_isimip_parallel` stores `gev_shape_k` (ξ) and `gev_scale_lambda`.
- **Peaks-Over-Threshold → GPD.** Model all exceedances above a high threshold *u* with a Generalized Pareto Distribution. POT uses more of the data than one-maximum-per-year and is the better estimator when the record is short (our OMAFRA/ERA5 panel is ~21 years), so it is the recommended default; GEV is retained for cross-checking and for compatibility with the ISIMIP attribution table.

The exceedance probability that drives the pure premium comes directly from the fitted GPD:

$$ P(X > x) = \zeta_u \left[ 1 + \xi \frac{x - u}{\sigma} \right]^{-1/\xi}, \qquad \zeta_u = P(X > u) $$

where ξ is the shape (tail heaviness) and σ the scale. ξ > 0 is a heavy (Fréchet-type) tail — the regime we expect for heat and drought under warming — and the estimator must be allowed to find it rather than being constrained to a thin-tailed family.

```python
# src/engine/trigger_distribution.py
"""Fit the tail of a weather index and read trigger/exit exceedance
probabilities from it. Peaks-Over-Threshold (GPD) primary, GEV cross-check.

Non-stationarity (engine rule 3): the fit is applied to the *detrended,
trend-reprojected* index residuals from risk_analyzer's methodology, then the
forward climatology mean for the target year is added back, so the distribution
describes the climate state at pricing time — never a stale historical mean.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import stats


@dataclass
class TailFit:
    threshold_u: float
    shape_xi: float
    scale_sigma: float
    exceedance_rate: float          # zeta_u = P(X > u), the base rate
    method: str                     # "POT-GPD" or "block-GEV"

    def exceedance_prob(self, x: float) -> float:
        """Annual P(index > x) for x >= threshold u."""
        if x < self.threshold_u:
            # Below the tail region we fall back to the empirical rate; the
            # parametric trigger is always set inside the tail so this branch
            # only guards degenerate contracts.
            return float(min(1.0, self.exceedance_rate * 2))
        z = (x - self.threshold_u) / self.scale_sigma
        if abs(self.shape_xi) < 1e-6:                       # Gumbel limit
            tail = np.exp(-z)
        else:
            base = max(0.0, 1.0 + self.shape_xi * z)
            tail = base ** (-1.0 / self.shape_xi)
        return float(self.exceedance_rate * tail)

    def return_period(self, x: float) -> float:
        p = self.exceedance_prob(x)
        return float(np.inf if p <= 0 else 1.0 / p)


def fit_pot(index_series: np.ndarray, quantile: float = 0.90) -> TailFit:
    """Fit a GPD to peaks over the `quantile` threshold of the index."""
    x = np.asarray(index_series, dtype=float)
    x = x[np.isfinite(x)]
    u = float(np.quantile(x, quantile))
    excesses = x[x > u] - u
    if excesses.size < 5:
        raise ValueError("Too few exceedances to fit a stable GPD; lower u "
                         "or pool units with a regional (max-stable) fit.")
    # scipy genpareto: shape c == xi, loc fixed at 0 (excesses already shifted).
    xi, _, sigma = stats.genpareto.fit(excesses, floc=0.0)
    zeta_u = float((x > u).mean())
    return TailFit(u, float(xi), float(sigma), zeta_u, "POT-GPD")


def fit_gev(block_maxima: np.ndarray) -> TailFit:
    """Block-maxima GEV cross-check; parameters align with climate_isimip_parallel."""
    m = np.asarray(block_maxima, dtype=float)
    m = m[np.isfinite(m)]
    xi, loc, scale = stats.genextreme.fit(m)
    # scipy genextreme uses c = -xi convention; store the EVT-standard xi.
    return TailFit(threshold_u=float(loc), shape_xi=float(-xi),
                   scale_sigma=float(scale), exceedance_rate=1.0,
                   method="block-GEV")
```

**Short-record mitigation.** Twenty-one years is thin for a tail fit. Two standard remedies, both compatible with the schema: (1) **spatial pooling / regional frequency analysis** — pool the three pilot units into a homogeneous region, fit the tail on standardized exceedances, then re-scale per unit; this is a max-stable-process argument and it directly trades a little basis risk for a lot of estimation stability. (2) **Model-augmented fitting** — use the CanDCS 26-model ensemble (`ClimateData-CanDCS`) to extend the effective sample under a chosen SSP, keeping provenance isolated so observed and projected are never silently concatenated.

### 1.3 Joint peril probability — a copula, because perils co-occur

Winter wheat in Ontario does not face its perils independently. A hot, dry summer clusters heat stress with drought; a low-snow winter raises winterkill risk that the following spring's drought then compounds. Pricing each peril marginally and summing **understates portfolio tail risk**, because it ignores that bad years are bad across multiple axes at once. This is precisely why the project profile scopes `src/engine/` for "copula distributions and joint probability functions."

The construction (Sklar's theorem): fit each peril's marginal tail with the GPD above, transform each to a uniform via its own CDF, then bind the uniforms with a copula that carries the dependence. For agricultural extremes a **Student-t copula** is the right default — unlike a Gaussian copula it has non-zero *tail dependence*, so it reproduces the empirical fact that extremes coincide. Fit the correlation matrix and degrees of freedom on the standardized residuals; the multivariate CanDCS-M6 product feeds this directly because it preserves inter-variable dependence in the projections.

```python
# src/engine/joint_peril.py
"""Multi-peril joint distribution via a Student-t copula over GPD margins.

Tail dependence is the whole point: a Gaussian copula would decouple the
extremes and understate the compound hot-and-dry / cold-and-bare tail that the
biological engine (interaction_weight=4.0) says is the dominant loss driver.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import stats
from scipy.linalg import cholesky

from .trigger_distribution import TailFit


@dataclass
class TCopula:
    corr: np.ndarray        # p x p correlation matrix
    dof: float              # degrees of freedom (low dof => strong tail dependence)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Return n x p uniforms with the fitted t-copula dependence."""
        p = self.corr.shape[0]
        L = cholesky(self.corr, lower=True)
        z = rng.standard_normal((n, p)) @ L.T
        g = rng.chisquare(self.dof, size=n) / self.dof
        t = z / np.sqrt(g)[:, None]                 # multivariate-t draws
        return stats.t.cdf(t, df=self.dof)          # -> uniforms


def fit_t_copula(residual_matrix: np.ndarray, dof: float = 5.0) -> TCopula:
    """Fit correlation on rank-transformed residuals (dof set by profiling/MLE)."""
    ranks = np.apply_along_axis(stats.rankdata, 0, residual_matrix)
    u = ranks / (residual_matrix.shape[0] + 1)
    normal_scores = stats.norm.ppf(u)
    corr = np.corrcoef(normal_scores, rowvar=False)
    return TCopula(corr=corr, dof=dof)
```

### 1.4 Actuarial pricing — non-stationary Monte-Carlo pure premium

Everything above feeds the pricer. The pricing identity for a linear-ramp parametric contract is:

> **Pure premium** = E[ payout(index) ], where
> `payout(index) = clip( tick_value_cad × (index − trigger_threshold), 0, max_payout_cad )`

and `tick_value_cad = sum_insured_cad / (exit_threshold − trigger_threshold)` — the fields already defined on `active_contracts`. The pure premium is the expected loss cost; the **office premium** the farmer pays adds loadings.

Because the loss is a non-linear (clipped, ramped) function of correlated, heavy-tailed indices, there is no clean closed form — we **Monte-Carlo** it. Crucially the simulation is **non-stationary**: each draw is evaluated against the climate state of the *coverage year*, obtained by shifting the fitted distribution along the CanDCS-derived trend vector (`temperature_slope_per_year`, `soil_moisture_slope_per_year`) that the engine already carries in `non_stationary_trend`. We never simulate off a flat historical climatology.

```python
# src/pricing/parametric_pricer.py
"""Non-stationary Monte-Carlo pricer for a linear-ramp parametric contract.

Prices the expected payout under the *coverage-year* climate, not the
historical mean: the fitted index tail is shifted by the CanDCS-derived trend
vector to the target year before simulation (engine rule 3). The climate-change
share of the premium is reported explicitly via the ISIMIP attributable-risk
ratio, so an actuary can see how much of the rate is warming.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.engine.trigger_distribution import TailFit
from src.engine.joint_peril import TCopula


@dataclass
class ContractTerms:
    sum_insured_cad: float
    trigger_threshold: float
    exit_threshold: float
    max_payout_cad: float
    deductible_cad: float = 0.0

    @property
    def tick_value_cad(self) -> float:
        span = self.exit_threshold - self.trigger_threshold
        if span <= 0:
            raise ValueError("exit_threshold must exceed trigger_threshold")
        return self.sum_insured_cad / span


@dataclass
class Loadings:
    expense_ratio: float = 0.15         # acquisition + admin, % of office premium
    risk_margin_kappa: float = 0.25     # cost-of-capital load on tail volatility
    reinsurance_margin: float = 0.05
    attributable_risk_ratio: float = 1.0  # climate-change loading (ISIMIP)


@dataclass
class Quote:
    pure_premium_cad: float
    office_premium_cad: float
    rate_on_line_pct: float
    expected_shortfall_cad: float       # CVaR(99): capital the tail demands
    climate_change_load_cad: float
    trigger_probability: float
    n_paths: int


def _trend_shift(fit: TailFit, slope_per_year: float, years_ahead: float) -> TailFit:
    """Reproject the tail threshold/location to the coverage-year climate.

    A warming (or drying) slope moves the whole exceedance curve, so the SAME
    physical trigger becomes more probable in the future. This is the hook the
    engine spec requires: localized IPCC/NGFS slope in, forward tail out.
    """
    shift = slope_per_year * years_ahead
    return TailFit(fit.threshold_u + shift, fit.shape_xi, fit.scale_sigma,
                   fit.exceedance_rate, fit.method + "+trend")


def price_contract(terms: ContractTerms,
                   index_fit: TailFit,
                   loadings: Loadings,
                   trend_slope_per_year: float,
                   years_ahead: float,
                   n_paths: int = 200_000,
                   seed: int = 7) -> Quote:
    """Single-peril non-stationary MC price. For multi-peril, drive the index
    draws from a TCopula.sample() column instead of the marginal below."""
    rng = np.random.default_rng(seed)

    fit = _trend_shift(index_fit, trend_slope_per_year, years_ahead)

    # Inverse-transform sample the index tail. Draw uniforms, invert the GPD
    # survival function to get index realisations at the coverage-year climate.
    u = rng.random(n_paths)
    # Map uniform -> index via the fitted survival function (numeric inverse).
    grid = np.linspace(fit.threshold_u,
                       fit.threshold_u + 12 * fit.scale_sigma, 4000)
    surv = np.array([fit.exceedance_prob(x) for x in grid])
    # Only the tail region is parametric; body draws map to sub-trigger (no pay).
    idx = np.interp(u, surv[::-1], grid[::-1], left=grid[-1], right=grid[0])
    below = u > fit.exceedance_rate
    idx[below] = fit.threshold_u - 1.0        # below tail => no payout

    gross = np.clip(terms.tick_value_cad * (idx - terms.trigger_threshold),
                    0.0, terms.max_payout_cad)
    payout = np.clip(gross - terms.deductible_cad, 0.0, terms.max_payout_cad)

    pure = float(payout.mean())
    trigger_p = float((payout > 0).mean())

    # Tail capital: CVaR at 99% (mean of the worst 1% of payout paths).
    q99 = np.quantile(payout, 0.99)
    es99 = float(payout[payout >= q99].mean()) if np.any(payout >= q99) else pure

    # Climate-change share: pure premium at counterfactual (no-trend) climate.
    cf_fit = index_fit
    u2 = rng.random(n_paths)
    surv2 = np.array([cf_fit.exceedance_prob(x) for x in grid])
    idx2 = np.interp(u2, surv2[::-1], grid[::-1], left=grid[-1], right=grid[0])
    idx2[u2 > cf_fit.exceedance_rate] = cf_fit.threshold_u - 1.0
    pure_cf = float(np.clip(terms.tick_value_cad * (idx2 - terms.trigger_threshold),
                            0.0, terms.max_payout_cad).mean())
    climate_load = max(0.0, pure - pure_cf)

    # Office premium: pure + risk margin (cost of holding tail capital) +
    # expense + reinsurance, grossed up. Attributable-risk ratio is an explicit,
    # separable loading so the climate component is auditable (Pillar 4 / E-23).
    risk_margin = loadings.risk_margin_kappa * (es99 - pure)
    technical = (pure + risk_margin) * loadings.attributable_risk_ratio
    office = technical * (1 + loadings.reinsurance_margin) / (1 - loadings.expense_ratio)

    rate = 100.0 * office / terms.sum_insured_cad
    return Quote(round(pure, 2), round(office, 2), round(rate, 4),
                 round(es99, 2), round(climate_load, 2),
                 round(trigger_p, 4), n_paths)
```

The design choices worth defending to an actuary: the **risk margin is a cost-of-capital load on the tail** (proportional to CVaR − mean), not a flat percentage, so genuinely dangerous contracts cost more; the **climate-change loading is separable and reported** (`climate_change_load_cad`) rather than buried, which is what makes the price defensible under OSFI E-23 model documentation; and the whole thing is **non-stationary by construction** — remove the trend shift and the price is wrong, not merely conservative.

### 1.5 How this maps back onto the existing engine

The biological engine (`Y_loss`) and this pricer are two views of the same risk and must be reconciled, not run in parallel. The `basis_risk_score` on `active_contracts` is exactly the residual between the **index-implied payout** (this pricer) and the **biological/actual loss** (`biological_engine.py` `Y_loss` × exposure). Minimising that residual by tuning `trigger_threshold` and `exit_threshold` against the backtest is the calibration objective of Pillar 4.

---

## Pillar 2 — Frontend Workflow (React / Next.js)

The dashboard has one conversion goal — **field drawn → four inputs → instant quote** — and everything else is secondary. Architecturally it is a Next.js (App Router) app; quoting is interactive and personalised, so the quote route is a client component that calls the FastAPI pricing service, while marketing/education pages stay server-rendered for SEO.

### 2.1 Route and component structure

```
app/
├── (marketing)/            # SSG: landing, how-it-works, peril explainers
├── quote/
│   ├── page.tsx            # client: the interactive quoting flow (below)
│   ├── MapDrawer.tsx       # Mapbox GL + Mapbox Draw polygon capture
│   ├── ExposurePanel.tsx   # the four instant-quote inputs
│   ├── QuoteCard.tsx       # premium, rate-on-line, trigger prob, payout curve
│   └── useQuote.ts         # debounced POST /quote, optimistic UI
├── policies/               # authenticated: in-force contracts, payout status
└── api/                    # Next route handlers proxying to FastAPI (auth, rate-limit)
```

### 2.2 Field boundary capture — the map is the primary input

The grower defines their exposure by **drawing the field**, not typing coordinates. **Mapbox GL JS + `@mapbox/mapbox-gl-draw`** is the production recommendation over Leaflet for this use case: vector tiles give smooth zoom over rural Ontario, and it ships with satellite imagery the farmer can trace against (Leaflet + `leaflet-draw` is a fine lighter-weight fallback if you want to avoid Mapbox billing). The interaction:

1. Geolocate/search to the farm; switch to satellite basemap.
2. The grower traces the field with the polygon tool, or drops a pin and accepts an auto-suggested parcel boundary (from an AAFC Annual Crop Inventory or cadastral overlay) that they then edit.
3. On completion the client computes area with `@turf/area`, validates the ring is closed and non-self-intersecting (`@turf/boolean-valid`), and shows hectares live.
4. The polygon is sent as **GeoJSON** to the backend, which is what PostGIS ingests directly (Pillar 3).

The drawn geometry is the single most important input because the price is area-weighted over exactly this polygon (Pillar 1.1), and a mis-drawn field is a basis-risk liability, so the UI should nudge accuracy (snap-to-satellite, area sanity check against the county average field size).

### 2.3 The Instant-Quote inputs — the minimum viable exposure set

Beyond the polygon, the pricer needs only four grower-supplied inputs; everything else (soil, climatology, tail fit) is looked up server-side from the field location. Keeping this set minimal is a conversion decision.

| Input | Type | Feeds | Why it is required |
|---|---|---|---|
| **Crop & variety** | select (`winter_wheat`, winter-hardiness class) | phenology params, winterkill sensitivity | Sets the GDD flowering window and cold tolerance. |
| **Expected yield (t/ha)** | number, prefilled with county OMAFRA trend | `sum_insured_cad` exposure | The revenue at risk; prefill from `historical_yields` trend so the farmer just confirms. |
| **Price / revenue basis (CAD/t)** | number, prefilled with current cash/board price | `sum_insured_cad` | Converts yield loss to dollars insured. |
| **Coverage level** | slider (e.g. 70–90% of expected) | `trigger_threshold`, `deductible_cad` | The retention/attachment the grower chooses; trades premium against protection. |

From these plus the polygon, the flow POSTs to `/quote` and renders in well under a second: **office premium, rate on line, annual trigger probability, and a payout curve** (payout vs index) so the farmer sees exactly what weather pays what. The `basis_risk_score` is surfaced honestly as a "how closely this tracks your real losses" indicator — hiding it would be both a trust and an E-23 problem.

### 2.4 State and API contract

`useQuote.ts` debounces input changes (~400 ms) and issues an idempotent `POST /quote` with `{ geometry, crop, expected_yield, price, coverage_level }`; the response is cached by input hash so slider nudges feel instant. Binding is a separate authenticated `POST /policies` that writes an `active_contracts` row. Never price on the client — the tail fit, soil lookup, and trend vector all live server-side, and the quote must be reproducible for audit.

---

## Pillar 3 — Data Infrastructure (PostGIS + FastAPI)

### 3.1 Why PostGIS, and the geospatial ⇄ temporal linkage

The core modelling relationship is "**this polygon** experienced **this weather** over **this season**." That is a spatial join against a time series, which is PostGIS's home ground. We promote the SQLite `spatial_units` (centroid pair) to a true geometry table and separate the slow-changing **spatial** dimension from the fast-growing **temporal** dimension so each scales independently.

```sql
-- Extensions
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS postgis_raster;   -- for gridded climate as raster

-- 1. FIELDS: the insurable geometry (promotes spatial_units to real polygons)
CREATE TABLE fields (
    field_id        BIGSERIAL PRIMARY KEY,
    unit_code       TEXT UNIQUE NOT NULL,              -- ON-HUR, ...
    policyholder_id BIGINT REFERENCES policyholders(policyholder_id),
    geom            GEOMETRY(MultiPolygon, 4326) NOT NULL,  -- the drawn field
    centroid        GEOGRAPHY(Point, 4326)
                    GENERATED ALWAYS AS (ST_Centroid(geom)::geography) STORED,
    area_ha         DOUBLE PRECISION
                    GENERATED ALWAYS AS (ST_Area(geom::geography)/10000.0) STORED,
    -- CanSIS-derived soil traits (drive biological vulnerability)
    soil_texture_class     TEXT,
    soil_awc_mm            DOUBLE PRECISION,
    drainage_class         TEXT,
    agro_ecozone           TEXT,
    elevation_m            DOUBLE PRECISION
);
CREATE INDEX fields_geom_gix ON fields USING GIST (geom);
CREATE INDEX fields_centroid_gix ON fields USING GIST (centroid);

-- 2. CLIMATE_OBSERVATIONS: the temporal dimension, partitioned by year.
--    One row per field x date x variable-set x provenance. Large and append-only.
CREATE TABLE climate_observations (
    field_id     BIGINT NOT NULL REFERENCES fields(field_id),
    obs_date     DATE   NOT NULL,
    t2m_max_c    REAL, t2m_min_c REAL,
    precip_mm    REAL, snow_depth_m REAL, soil_moisture_vol REAL,
    data_source  TEXT   NOT NULL,          -- 'ERA5-Land' | 'ECCC-STATION' | 'ClimateData-CanDCS'
    PRIMARY KEY (field_id, obs_date, data_source)
) PARTITION BY RANGE (obs_date);
-- yearly partitions: climate_observations_2025, _2026, ... created by a maintenance job

-- 3. SEASONAL_INDICES: the reduced per-(field, crop_year) vectors the engine prices on
CREATE TABLE seasonal_indices (
    field_id                 BIGINT NOT NULL REFERENCES fields(field_id),
    crop_year                INT    NOT NULL,
    heat_stress_days_gt30    REAL,
    overwinter_min_temp_c    REAL,
    cold_without_snow_days   REAL,
    max_consecutive_dry_days INT,
    min_soil_moisture_vol    REAL,
    data_source              TEXT NOT NULL,
    PRIMARY KEY (field_id, crop_year, data_source)   -- provenance in the key, per the contract
);

-- 4. CONTRACTS: the parametric structure (mirrors active_contracts)
CREATE TABLE contracts (
    contract_id      BIGSERIAL PRIMARY KEY,
    field_id         BIGINT REFERENCES fields(field_id),
    coverage_year    INT,
    index_basis      TEXT,                 -- 'flowering_heat_stress_index'
    sum_insured_cad  NUMERIC(14,2),
    trigger_threshold NUMERIC, exit_threshold NUMERIC,
    tick_value_cad   NUMERIC, max_payout_cad NUMERIC, deductible_cad NUMERIC,
    premium_cad      NUMERIC, basis_risk_score REAL,
    contract_status  TEXT DEFAULT 'active',
    inception_date   DATE, expiry_date DATE
);
```

The linkage query — pull a field's season of weather for a fit — is a single indexed join, and because `climate_observations` is range-partitioned by date, a one-season query only touches one or two partitions:

```sql
SELECT c.obs_date, c.t2m_max_c, c.precip_mm, c.snow_depth_m
FROM   climate_observations c
JOIN   fields f USING (field_id)
WHERE  f.unit_code = 'ON-HUR'
  AND  c.data_source = 'ERA5-Land'
  AND  c.obs_date BETWEEN '2025-09-15' AND '2026-06-30';
```

Gridded source cubes can additionally live as `postgis_raster` tiles so extraction is `ST_Clip(rast, field.geom)` server-side, but caching reduced NetCDF locally (Pillar 1.1) is faster for repeated fits — use raster for ad-hoc spatial queries, cached NetCDF for the fit loop.

### 3.2 FastAPI service shape

FastAPI fronts the engine as a thin, typed, async layer. Pydantic models are the contract with the Next.js client; SQLAlchemy 2.0 + GeoAlchemy2 handle PostGIS; the CPU-bound tail fit and Monte-Carlo run in a worker pool (or a Celery/RQ queue for anything that can't meet the sub-second budget synchronously).

```python
# app/api/quote.py
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from geojson_pydantic import Polygon

router = APIRouter()

class QuoteRequest(BaseModel):
    geometry: Polygon
    crop: str = "winter_wheat"
    expected_yield_t_ha: float = Field(gt=0)
    price_cad_per_t: float = Field(gt=0)
    coverage_level: float = Field(ge=0.5, le=0.95)

class QuoteResponse(BaseModel):
    office_premium_cad: float
    rate_on_line_pct: float
    trigger_probability: float
    climate_change_load_cad: float
    basis_risk_score: float
    payout_curve: list[tuple[float, float]]   # (index, payout) for the UI plot

@router.post("/quote", response_model=QuoteResponse)
async def quote(req: QuoteRequest, svc=Depends(get_pricing_service)):
    # 1. Persist/resolve field geometry -> soil + climatology lookup (PostGIS)
    # 2. Fetch cached seasonal-index history for the field's grid cell
    # 3. Fit tail (POT-GPD) + derive coverage-year trend slope (CanDCS)
    # 4. Monte-Carlo price (src/pricing/parametric_pricer.py)
    return await svc.instant_quote(req)
```

### 3.3 Automated payout triggers — the settlement pipeline

The parametric promise is **fast, objective settlement**, so this pipeline is a first-class product, not a batch afterthought. It is event-driven and, critically, **decoupled from the quoting path**:

1. **Ingest (scheduled).** A daily worker pulls the settlement-grade observation for each in-force field's index — for winter wheat this is the audited **ECCC station / ERA5-Land** value for the flowering-heat, over-winter-cold, and establishment-drought windows — and writes it to `climate_observations` (`data_source = 'ECCC-STATION'`). Using an independent, published measurement rather than the quoting reanalysis is what makes the trigger objective and disputable-in-court.
2. **Evaluate.** As each season window closes, a settlement worker recomputes the contract's `index_basis` value and compares it to `trigger_threshold`. This is a deterministic function of published data, so it is auditable and reproducible.
3. **Trigger event.** If the index crosses the trigger, emit a `payout_triggered` event (row in a `payout_events` table + message on a queue) carrying the computed payout `clip(tick × (index − trigger), 0, max_payout)`. State transitions are idempotent and keyed on `(contract_id, crop_year, window)` so a re-run of the day's job never double-pays.
4. **Human-in-the-loop gate.** Per OSFI E-23, an automated payout **decision** above a threshold routes to an underwriter for release rather than auto-disbursing; below it can auto-approve. The event carries the full lineage (source station, index value, threshold, computed amount) for the audit log.
5. **Notify & disburse.** On release, notify the grower (the `policies/` dashboard flips to "paid") and hand off to the payments rail.

Do not build settlement on live IoT field sensors as the primary trigger — they drift, fail, and are game-able; use published ECCC/reanalysis data as the contractual index and treat any on-farm sensors as *basis-risk monitoring*, not the settlement source.

---

## Pillar 4 — Regulatory & Basis-Risk Considerations

### 4.1 Basis risk is the product's central risk

Basis risk is the gap between **what the index pays** and **what the farmer actually lost**. In parametric insurance it is the whole ballgame: a farmer who suffers a real loss but gets no payout (or pays premium for years and the trigger never fires when it should) will not renew, and an insurer whose payouts don't track true losses can't manage capital. The schema already elevates this to a KPI — `basis_risk_score ∈ [0,1]` on every contract — and §3 of the technical blueprint anchors the whole validation pilot on it.

Four Ontario-specific basis-risk pitfalls:

**Spatial basis risk.** A ~10 km CanDCS cell or a 9–31 km ERA5 cell is coarser than a field, and Ontario's lake-effect gradients (Huron, Erie shorelines) and elevation create real within-cell heterogeneity. A trigger read from a cell centroid can miss a localized frost or a convective dry pocket. *Mitigation:* area-weight over the drawn polygon (Pillar 1.1), not the centroid; blend the nearest ECCC station with the reanalysis; and record an explicit `grid_offset_km` on each field (the `basis_risk_note` pattern already in the asset config).

**Temporal / phenological basis risk.** A fixed-calendar index fires on "heat in late June" even in a year when the crop flowered early and was already safe, or misses heat that lands on an unusually late flowering. *Mitigation:* the engine already locates the flowering window in **thermal time (GDD)**, not calendar dates, so the index window tracks the actual crop stage — keep the settlement index phenology-gated, not date-gated.

**Peril / design basis risk.** The index proxies for yield loss but the farmer's loss can come from an un-indexed peril (disease, a wet harvest, lodging). *Mitigation:* multi-peril index design (heat + drought + winterkill via the copula, Pillar 1.3) covers more of the loss variance than any single index; be explicit with the grower about what is and isn't covered so expectations match the `basis_risk_score`.

**Data / measurement basis risk.** The settlement station is not on the field; station moves, gaps, and reanalysis error inject noise. *Mitigation:* named provenance and a fixed, published settlement source agreed at binding.

### 4.2 The NDVI + ground-station mitigation strategy

The strongest basis-risk reduction combines **independent observation modalities** so each covers the other's blind spot:

- **Satellite NDVI / vegetation indices** (Sentinel-2 at 10 m, MODIS/VIIRS for high-cadence, or the AAFC crop inventory) measure the **plant's actual response** — greenness, biomass, senescence timing — directly on the field. NDVI catches loss pathways a weather index misses (it integrates the crop's true condition) and delivers field-scale spatial resolution the climate grid can't.
- **Local ground stations** (ECCC) provide the **audited, disputable, published** weather measurement that a satellite can't — the legally clean settlement number.

The production pattern is a **hybrid / stacked index**: use the weather index (station + reanalysis) as the primary, legally robust trigger, and use NDVI as an **independent corroboration and gap-fill layer** — a "double trigger" that reduces false payouts (index fires but the crop is visibly fine → NDVI vetoes/damps) and false non-payouts (crop is visibly failing but the single weather index didn't cross → NDVI evidence supports a supplementary payout or flags the contract for review). Feeding NDVI-derived condition back into the `basis_risk_score` calibration is exactly the "combination of satellite NDVI and local ground stations" the brief calls for, and it is the practical mechanism for driving that score down over successive seasons.

Operationally: ingest Sentinel-2 NDVI per field as another `climate_observations`-style provenance, regress realized OMAFRA yield anomaly on *both* the weather index and the NDVI trajectory in the backtest (§3 of the blueprint), and choose the trigger design that minimizes out-of-sample basis risk on 2020–2024 held-out years.

### 4.3 Regulatory posture (Ontario / Canada, mid-2026)

The regulatory analysis is developed in full in `docs/technical_blueprint.md` §4; the load-bearing points for this architecture:

- **No in-force federal AI statute.** Bill C-27 / AIDA died at prorogation (Jan 2025) and was not revived. Design to principles, not a nonexistent law.
- **Privacy: PIPEDA** governs now; field boundaries and yields are commercially sensitive and can be personal information for an identifiable operator, so minimize collection and default to aggregated resolution.
- **OSFI Guideline E-23 (Model Risk Management)** — final 11 Sep 2025, **effective 1 May 2027** — is the binding constraint that actually reaches FarmRisk *through any FRFI insurer partner*. It applies to AI/ML models used by federally regulated insurers. The architecture ships E-23 readiness as a **product feature**: separable and reported climate loading (Pillar 1.4), full provenance lineage on every score (`data_source`), a physical/inspectable damage function rather than a black box, versioned parameter sets, out-of-sample backtesting, drift monitoring (non-stationarity means calibration decays by design), and a documented human-in-the-loop gate on automated payout release (Pillar 3.3).
- **Insurance licensing.** Parametric weather cover in Ontario is still insurance and must be written on a licensed paper or via a fronting/MGA arrangement with a licensed insurer — a distribution/underwriting decision to settle before launch, not an engineering one, but it shapes the E-23 obligations you inherit.

None of the above is legal advice — it's the engineering-relevant reading of the current landscape, and the licensing and FRFI-partner questions should be confirmed with counsel and the partner insurer's compliance team before binding real risk.

---

## Appendix — Build order

A pragmatic sequence that keeps a working system at every step:

1. **PostGIS migration** of the existing star schema; load the three pilot fields as real polygons (Pillar 3.1).
2. **xarray index extractor** wired to cached ERA5-Land; reproduce the existing `climate_indices_historical` vectors from grids (Pillar 1.1).
3. **Tail fit + single-peril pricer**; reconcile its implied payout against `biological_engine` `Y_loss` on the backtest, tune `basis_risk_score` (Pillars 1.2, 1.4, 4.1).
4. **Copula multi-peril** upgrade once single-peril is validated (Pillar 1.3).
5. **FastAPI `/quote`** over the pricer; **Next.js quote flow** against it (Pillars 2, 3.2).
6. **Settlement pipeline** with the human-in-the-loop gate and audit log (Pillar 3.3).
7. **NDVI corroboration layer** and out-of-sample basis-risk validation (Pillar 4.2), gating the live pilot.

## Sources

- ERA5 / ERA5-Land — [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)
- Environment and Climate Change Canada historical station data — [ECCC](https://climate.weather.gc.ca/)
- ClimateData.ca CanDCS-U6 / CanDCS-M6 downscaled scenarios — [ClimateData.ca](https://climatedata.ca/about/our-data/)
- Coles, S. (2001), *An Introduction to Statistical Modeling of Extreme Values* — GEV/GPD, Peaks-Over-Threshold.
- Embrechts, McNeil & Straumann — copulas and tail dependence in dependent extremes.
- OSFI Guideline E-23, Model Risk Management (effective 2027) — [OSFI](https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/guideline-e-23-model-risk-management-2027)
- Internal: `docs/technical_blueprint.md`, `docs/data_dictionary.md`, `src/engine/biological_engine.py`, `src/analytics/risk_analyzer.py`, `src/ingestion/climate_adapter.py`.
