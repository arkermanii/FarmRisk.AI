# FarmRisk.AI — Risk Engine Technical Specification

**Components:** Counterfactual Risk Engine · Effective Precipitation Filter · Climate Adaptation Credit
**Stack:** Python · `xarray` · `dask` · `scipy.stats` · `numpy`
**Author role:** Lead Climate Data Scientist & Software Architect
**Status:** Formal module specification · extends `src/engine`, `src/ingestion`, and the existing `climate_isimip_parallel` attribution table (`docs/data_dictionary.md`)
**Date:** 2026-07-06

---

## 1. Overview

This specification formalizes three modules of the FarmRisk risk engine. Each is a self-contained, importable unit under `src/`, and each honours the two engine invariants already load-bearing across the codebase:

- **Non-stationarity.** No module ever reduces climate to a naive historical mean. Every distribution is either explicitly a *factual* / *counterfactual* pair, or is projected forward along a localized trend vector.
- **Provenance isolation.** No fit, ratio, or price ever mixes `data_source` values. Each ingested array carries a provenance tag; combining two tags in one statistical operation raises `ProvenanceError` rather than silently averaging them. This is enforced in code, not left to convention.

The three modules and where they live:

| Module | Path | Consumes | Produces |
|---|---|---|---|
| 1. Counterfactual Risk Engine | `src/engine/counterfactual_engine.py` | Factual cube (`ERA5-Land` + ISIMIP `obsclim`), Counterfactual cube (ISIMIP `counterclim` / pre-industrial) | `AttributionResult` → **Climate Attribution Loading** `λ_attr` |
| 2. Effective Precipitation Filter | `src/ingestion/effective_precip.py` | Daily precipitation `DataArray` (any single provenance) + soil AWC | `effective_precip_mm`, `runoff_mm` seasonal indices |
| 3. Climate Adaptation Credit | `src/pricing/adaptation_credit.py` | GDD factual/counterfactual, grower adaptation evidence, base premium | **Climate Adaptation Credit** `C` → net premium |

They compose into a single pricing identity:

```
office_premium = pure_premium
               × (1 + λ_attr)            ← Module 1 (climate attribution loading)
               − C                       ← Module 3 (adaptation credit)   [floored]
```

where `pure_premium` is computed on a loss distribution whose water-supply term is `effective_precip_mm` from Module 2, not raw precipitation.

### 1.1 End-to-end data flow

```
                    ┌───────────────────────── PROVENANCE-TAGGED INGESTION ─────────────────────────┐
   ERA5-Land  ──►   │  factual cube (obsclim)      counterfactual cube (counterclim / pre-industrial) │
   ISIMIP     ──►   │        │                                   │                                     │
                    └────────┼───────────────────────────────────┼─────────────────────────────────┘
                             ▼                                   ▼
                    ┌───────────────── MODULE 2 ─────────────────┐   (applied identically, per provenance,
                    │  Effective Precipitation Filter            │    never crossing the two worlds)
                    │  daily precip → effective / runoff split   │
                    └────────┬───────────────────────────────────┘
                             ▼ effective_precip_mm (water-supply term)
                    ┌───────────────── MODULE 1 ─────────────────┐
                    │  Counterfactual Risk Engine                │
                    │  GEV fit per world → exceedance p_f, p_c   │
                    │  RR = p_f / p_c → λ_attr = clip(RR − 1)     │
                    └────────┬───────────────────────────────────┘
                             ▼ λ_attr  +  GDD_factual / GDD_counter
                    ┌───────────────── MODULE 3 ─────────────────┐
                    │  Climate Adaptation Credit                 │
                    │  ΔY_pot(GDD) × adaptation score φ → C       │
                    └────────┬───────────────────────────────────┘
                             ▼
                    net_premium = pure×(1+λ_attr) − C   [floored at expense recovery]
```

The symmetry between Modules 1 and 3 is deliberate and is the intellectual core of the platform: **the same attribution machine that *charges* for harmful warming *credits* for beneficial warming a grower is positioned to capture.** Module 1 produces a positive loading when the factual climate is more hazardous than the counterfactual (`RR > 1`); Module 3 produces a credit when warming has lifted yield potential (`ΔY_pot > 0`) *and* the grower has demonstrably adapted to capture it.

---

## 2. Module 1 — Counterfactual Risk Engine

### 2.1 Logic

The engine answers one question: *how much of the current hazard is attributable to anthropogenic climate change?* It does so by comparing two parallel worlds for the same field and hazard variable (default: the flowering-heat-stress index that `climate_isimip_parallel` already uses as `hazard_variable`):

- **Factual world** — the climate that actually occurred: `ERA5-Land` observations blended with ISIMIP `obsclim` bias-corrected reanalysis.
- **Counterfactual world** — the climate that *would* have occurred without anthropogenic forcing: ISIMIP `counterclim` (pre-industrial-forcing) runs.

For each world it fits the **tail** of the hazard distribution with a GEV (`scipy.stats.genextreme`, consistent with the `gev_shape_k` / `gev_scale_lambda` columns already in the schema), reads the annual exceedance probability at a fixed structural design threshold, and forms the **attributable risk ratio** `RR = P_factual / P_counterfactual`. The **Climate Attribution Loading** is then `λ_attr = clip(RR − 1, λ_min, λ_max)`.

Because `RR < 1` is possible (warming reduced a given hazard — e.g. winterkill frequency falls as winters warm), `λ_attr` can be negative, i.e. a structural credit. This is the same estimator running in both directions, which is what makes the pricing defensible under OSFI E-23: a single, inspectable attribution mechanism, not two ad-hoc rules.

### 2.2 Python — `src/engine/counterfactual_engine.py`

```python
"""FarmRisk.AI — Engine: Counterfactual Risk Engine.

Isolates the anthropogenic climate-change signal by comparing a *factual*
hazard distribution (ERA5-Land + ISIMIP obsclim) against a *counterfactual*
one (ISIMIP counterclim / pre-industrial forcing), and converts the ratio of
tail-exceedance probabilities into a Climate Attribution Loading.

Provenance isolation is enforced structurally: each world is a ProvenanceCube
carrying exactly one source tag, and any attempt to combine two tags in a fit
raises ProvenanceError. The two worlds are compared only through their fitted
*parameters* — never by concatenating their raw samples.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import xarray as xr
from scipy import stats

# Structural design level of the hazard index at which exceedance is read.
# Mirrors HEAT_DESIGN_THRESHOLD in the existing climate_adapter.
HAZARD_DESIGN_THRESHOLD: float = 8.0
LOADING_CLIP = (-0.5, 3.0)   # attribution loading floor/ceiling (credit/charge)


class ProvenanceError(RuntimeError):
    """Raised when two data_source tags would be mixed in one statistical op."""


@dataclass(frozen=True)
class ProvenanceCube:
    """A hazard-index sample with a single, immutable provenance tag."""
    index: xr.DataArray          # 1-D seasonal hazard index (dim: crop_year)
    data_source: str             # e.g. 'ERA5-Land+obsclim' or 'ISIMIP-counterclim'
    world: Literal["factual", "counterfactual"]

    def __post_init__(self) -> None:
        if self.index.ndim != 1:
            raise ValueError("hazard index must be a 1-D (crop_year) series")


@dataclass(frozen=True)
class GEVFit:
    shape_xi: float              # EVT-standard xi (ξ); >0 = heavy Frechet tail
    loc: float
    scale: float
    n: int

    def exceedance_prob(self, threshold: float) -> float:
        """Annual P(index > threshold) from the fitted GEV."""
        # scipy genextreme uses c = -xi. sf = 1 - CDF.
        return float(stats.genextreme.sf(threshold, c=-self.shape_xi,
                                         loc=self.loc, scale=self.scale))


@dataclass(frozen=True)
class AttributionResult:
    rr: float                    # P_factual / P_counterfactual
    p_factual: float
    p_counterfactual: float
    loading: float               # λ_attr = clip(RR - 1)
    factual_fit: GEVFit
    counterfactual_fit: GEVFit

    @property
    def is_credit(self) -> bool:
        return self.loading < 0.0


def _fit_gev(cube: ProvenanceCube) -> GEVFit:
    """Fit a GEV to one world's hazard index. dask-backed arrays are realised
    once here (never inside a pricing loop)."""
    x = np.asarray(cube.index.compute() if hasattr(cube.index.data, "dask")
                   else cube.index.values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8:
        raise ValueError(f"{cube.world}: need >=8 seasons for a stable GEV, "
                         f"got {x.size}; pool units or extend with the ensemble")
    c, loc, scale = stats.genextreme.fit(x)
    return GEVFit(shape_xi=float(-c), loc=float(loc), scale=float(scale), n=x.size)


def attribute_risk(factual: ProvenanceCube,
                   counterfactual: ProvenanceCube,
                   threshold: float = HAZARD_DESIGN_THRESHOLD) -> AttributionResult:
    """Compute the attributable risk ratio and Climate Attribution Loading.

    Provenance guard: the two cubes MUST carry different source tags AND the
    correct world labels; identical tags mean the caller has accidentally passed
    one world twice, which would yield RR == 1 and silently zero the loading.
    """
    if factual.world != "factual" or counterfactual.world != "counterfactual":
        raise ProvenanceError("world labels are crossed or wrong")
    if factual.data_source == counterfactual.data_source:
        raise ProvenanceError(
            f"factual and counterfactual share provenance "
            f"'{factual.data_source}' — refusing to attribute across one world")

    f_fit = _fit_gev(factual)
    c_fit = _fit_gev(counterfactual)
    p_f = f_fit.exceedance_prob(threshold)
    p_c = c_fit.exceedance_prob(threshold)

    # Guard the ratio: a vanishing counterfactual probability means the hazard
    # essentially did not exist without warming -> cap at the loading ceiling.
    if p_c <= 1e-9:
        rr = LOADING_CLIP[1] + 1.0
    else:
        rr = p_f / p_c
    loading = float(np.clip(rr - 1.0, *LOADING_CLIP))
    return AttributionResult(rr=float(rr), p_factual=float(p_f),
                             p_counterfactual=float(p_c), loading=loading,
                             factual_fit=f_fit, counterfactual_fit=c_fit)
```

### 2.3 Notes

The fit is realised out of `dask` exactly once, at the fit site, honouring the codebase rule "never re-hit the source inside a model-fit loop." The provenance guard is not decorative: passing the same world twice is the most likely operator error and would silently produce `RR = 1` (zero loading), so the code refuses it. The result object exposes `is_credit` so downstream pricing can branch cleanly when warming has *reduced* a hazard.

---

## 3. Module 2 — Effective Precipitation Filter

### 3.1 Logic

Total precipitation is a poor predictor of crop water supply because it counts water the crop never uses. This module converts a daily precipitation series into the fraction that is *agronomically effective* — infiltrated and available in the root zone — and separates the remainder as **runoff**, which drives erosion but contributes nothing to yield.

The effectiveness function is piecewise over daily event depth:

| Daily depth *p* (mm) | Regime | Effective portion |
|---|---|---|
| `0 < p < 5` | Light rain — interception & evaporation losses | `0.6 · p` (partially effective) |
| `5 ≤ p ≤ 20` | **Effective window** — infiltrates, stored in root zone | `p` (fully effective) |
| `20 < p ≤ 30` | Diminishing — intensity begins to exceed infiltration | `20 + 0.5·(p − 20)` |
| `p > 30` | **Runoff-dominated** — erosive, not stored | capped at the 30 mm ceiling; excess is runoff |

A second physical cap applies: a single day cannot bank more water than the soil's remaining available-water-capacity headroom (`soil_awc_mm`, already a `spatial_units` trait), so `effective = min(effective, awc_headroom)`. Everything not effective is runoff. The whole operation is vectorised over an `xarray`/`dask` `DataArray`, so it scales to a national daily grid without materialising it.

### 3.2 Python — `src/ingestion/effective_precip.py`

```python
"""FarmRisk.AI — Ingestion: Effective Precipitation Filter.

Splits a daily precipitation series into the agronomically *effective* depth
(infiltrated, root-zone-available) and *runoff* (erosive, non-yielding), using
a piecewise event-depth model bounded by the soil's available-water headroom.

Vectorised over xarray/dask so it applies unchanged to a single field series or
a national daily grid. Provenance-preserving: the output DataArrays inherit the
input's `data_source` attr and are never blended across sources.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr


@dataclass(frozen=True)
class EffectivenessBands:
    light_upper: float = 5.0      # below: interception/evap losses
    full_lower: float = 5.0       # effective window lower edge
    full_upper: float = 20.0      # effective window upper edge
    partial_upper: float = 30.0   # above: runoff-dominated
    light_efficiency: float = 0.6 # fraction of sub-5mm rain that is effective
    partial_efficiency: float = 0.5  # fraction of 20-30mm excess that infiltrates


def daily_effective(precip: xr.DataArray,
                    awc_headroom_mm: xr.DataArray | float | None = None,
                    bands: EffectivenessBands = EffectivenessBands()
                    ) -> tuple[xr.DataArray, xr.DataArray]:
    """Return (effective_mm, runoff_mm) DataArrays for a daily precip series.

    All comparisons are xarray-native so dask chunks are preserved; nothing is
    eagerly computed here.
    """
    b = bands
    p = precip.clip(min=0.0)

    # Piecewise effective depth built with xr.where (lazy, chunk-preserving).
    light = b.light_efficiency * p
    full = p
    partial = b.full_upper + b.partial_efficiency * (p - b.full_upper)
    ceiling = b.full_upper + b.partial_efficiency * (b.partial_upper - b.full_upper)

    eff = xr.where(p < b.light_upper, light,
          xr.where(p <= b.full_upper, full,
          xr.where(p <= b.partial_upper, partial, ceiling)))
    eff = eff.clip(min=0.0)

    # Physical soil cap: cannot store more than the root zone can hold today.
    if awc_headroom_mm is not None:
        eff = xr.ufuncs.minimum(eff, awc_headroom_mm) if hasattr(xr, "ufuncs") \
              else np.minimum(eff, awc_headroom_mm)

    runoff = (p - eff).clip(min=0.0)

    # Preserve provenance so downstream joins stay source-pinned.
    src = precip.attrs.get("data_source")
    for da, name in ((eff, "effective_precip_mm"), (runoff, "runoff_mm")):
        da.name = name
        if src is not None:
            da.attrs["data_source"] = src
    return eff, runoff


def seasonal_effective_precip(precip: xr.DataArray,
                              awc_headroom_mm: xr.DataArray | float | None = None,
                              time_dim: str = "time",
                              bands: EffectivenessBands = EffectivenessBands()
                              ) -> xr.Dataset:
    """Aggregate daily effective/runoff to per-season totals + an efficiency ratio.

    The efficiency ratio (effective / total) is itself a useful hazard signal:
    a season with high total but low efficiency is a flash-flood / drought-stress
    signature, invisible to a totals-only model.
    """
    eff, runoff = daily_effective(precip, awc_headroom_mm, bands)
    total = precip.clip(min=0.0)
    ds = xr.Dataset({
        "effective_precip_mm": eff.resample({time_dim: "1YS"}).sum(),
        "runoff_mm": runoff.resample({time_dim: "1YS"}).sum(),
        "total_precip_mm": total.resample({time_dim: "1YS"}).sum(),
    })
    ds["precip_efficiency"] = (ds["effective_precip_mm"] /
                               ds["total_precip_mm"].where(ds["total_precip_mm"] > 0))
    if (src := precip.attrs.get("data_source")) is not None:
        ds.attrs["data_source"] = src
    return ds
```

### 3.3 Notes

The `precip_efficiency` ratio is a modelling asset in its own right: two seasons with identical rainfall totals but different efficiencies represent different water-stress realities, which a totals-only feature cannot distinguish. Feeding effective (not total) precipitation into the drought half of the compounding damage function tightens the link between the index and actual on-farm loss — i.e. it directly reduces basis risk.

---

## 4. Module 3 — Climate Adaptation Credit

### 4.1 Mathematical logic

The credit rewards a grower for being *positioned to capture* a climate-driven improvement in yield potential. Two conditions must both hold: the warming must be **physically beneficial** at this site for this crop (`ΔY_pot > 0`), and the grower must have **demonstrably adapted** to capture it (`φ > 0`). Neither alone earns a credit — beneficial warming with no adaptation leaves the potential uncaptured, and adaptation under harmful warming cannot manufacture a benefit that doesn't exist.

**Step 1 — GDD → yield-potential response.** Winter-wheat yield potential is a concave function of seasonal Growing Degree Days, rising toward a physiological optimum `g*` and declining beyond it (accumulated heat stress):

$$ Y(g) = Y_{\max}\,\bigl[\,1 - \beta\,(g - g^{*})^{2}\,\bigr]^{+} $$

The climate-attributable change in potential is the difference between the factual and counterfactual GDD worlds (GDD from the *same* factual/counterfactual cubes as Module 1, preserving provenance):

$$ \Delta Y_{\text{pot}} = Y(g_{\text{factual}}) - Y(g_{\text{counterfactual}}) $$

`ΔY_pot > 0` means warming moved the site *toward* its thermal optimum (beneficial); `ΔY_pot < 0` means it overshot (harmful → Module 1 loading territory, no credit).

**Step 2 — Demonstrated adaptation score `φ ∈ [0,1]`.** A weighted blend of verifiable adaptation actions:

$$ \varphi = w_v\,m_v + w_t\,m_t, \qquad w_v + w_t = 1 $$

where the **variety-matching** score is a Gaussian on the gap between the chosen variety's GDD requirement and the site's projected GDD,

$$ m_v = \exp\!\left[-\left(\frac{g_{\text{req}} - g_{\text{factual}}}{\tau}\right)^{2}\right], $$

and the **planting-alignment** score `m_t ∈ [0,1]` measures how well the shifted planting date moves flowering out of the projected heat-risk window (computed by the phenology tracker).

**Step 3 — the credit.** Bounded, and proportional to the *captured* beneficial uplift:

$$ C = \eta_{\text{cap}}\;P_{\text{base}}\;\varphi\;\underbrace{\min\!\left(\frac{\Delta Y_{\text{pot}}}{Y_{\text{ref}}},\,1\right)^{+}}_{\text{captured uplift fraction}} $$

with `η_cap` a hard underwriting guardrail (default 0.40) so a credit can never exceed 40% of base premium. The net premium is floored at expense recovery so a credit can never drive price below the cost of servicing the policy:

$$ P_{\text{net}} = \max\!\bigl(P_{\text{base}} - C,\; f_{\text{floor}}\,P_{\text{base}}\bigr) $$

The construction guarantees monotonicity (more adaptation or more beneficial uplift ⇒ larger credit), symmetry with Module 1 (harmful warming ⇒ `ΔY_pot < 0` ⇒ `C = 0`, and the loading takes over), and solvency (`0 ≤ C ≤ η_cap·P_base`, `P_net ≥ f_floor·P_base`).

### 4.2 Python — `src/pricing/adaptation_credit.py`

```python
"""FarmRisk.AI — Pricing: Climate Adaptation Credit.

Rewards a grower for being positioned to capture a climate-driven gain in yield
potential. A credit accrues only when warming is physically BENEFICIAL at the
site (dY_pot > 0, via a concave GDD-yield response) AND the grower has
DEMONSTRABLY adapted (variety-GDD matching + planting-date shift). The credit is
bounded by an underwriting cap and the net premium is floored at expense
recovery, so the mechanism is always solvent.

Symmetry with the Counterfactual Risk Engine: harmful warming yields dY_pot < 0,
no credit, and Module 1's attribution loading prices the added risk instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GDDResponse:
    """Concave GDD -> yield-potential response for the insured crop."""
    g_opt: float = 1600.0        # GDD at physiological optimum (winter wheat)
    y_max: float = 6.5           # attainable yield at optimum (t/ha)
    beta: float = 8e-7           # curvature; heat-stress decline beyond g_opt

    def yield_potential(self, gdd: float) -> float:
        return float(max(0.0, self.y_max * (1.0 - self.beta * (gdd - self.g_opt) ** 2)))


@dataclass(frozen=True)
class AdaptationEvidence:
    """Verifiable adaptation inputs supplied/attested by the grower."""
    variety_gdd_requirement: float   # maturity GDD of the sown variety
    planting_alignment: float        # [0,1] flowering shifted out of heat window
    tau: float = 180.0               # variety-match tolerance (GDD)
    w_variety: float = 0.6
    w_timing: float = 0.4

    def score(self, gdd_site_factual: float) -> tuple[float, float, float]:
        m_v = float(np.exp(-((self.variety_gdd_requirement - gdd_site_factual)
                             / self.tau) ** 2))
        m_t = float(np.clip(self.planting_alignment, 0.0, 1.0))
        phi = self.w_variety * m_v + self.w_timing * m_t
        return float(np.clip(phi, 0.0, 1.0)), m_v, m_t


@dataclass(frozen=True)
class CreditPolicy:
    eta_cap: float = 0.40        # max credit as fraction of base premium
    floor_frac: float = 0.35     # net premium floor (expense recovery)
    y_ref: float = 6.5           # normalising reference yield (t/ha)


@dataclass(frozen=True)
class CreditResult:
    delta_y_pot: float
    captured_uplift_frac: float
    adaptation_score: float
    variety_match: float
    credit_cad: float
    net_premium_cad: float
    base_premium_cad: float


def compute_adaptation_credit(base_premium_cad: float,
                              gdd_factual: float,
                              gdd_counterfactual: float,
                              evidence: AdaptationEvidence,
                              response: GDDResponse = GDDResponse(),
                              policy: CreditPolicy = CreditPolicy()) -> CreditResult:
    """Climate Adaptation Credit and resulting net premium.

    gdd_factual / gdd_counterfactual come from the SAME provenance-isolated
    factual/counterfactual cubes used by the Counterfactual Risk Engine, so the
    credit and the attribution loading are consistent by construction.
    """
    dY = response.yield_potential(gdd_factual) - \
         response.yield_potential(gdd_counterfactual)
    captured = float(np.clip(dY / policy.y_ref, 0.0, 1.0))   # 0 if warming harmful
    phi, m_v, _ = evidence.score(gdd_factual)

    credit = policy.eta_cap * base_premium_cad * phi * captured
    credit = float(np.clip(credit, 0.0, policy.eta_cap * base_premium_cad))
    net = max(base_premium_cad - credit, policy.floor_frac * base_premium_cad)

    return CreditResult(delta_y_pot=round(dY, 3),
                        captured_uplift_frac=round(captured, 4),
                        adaptation_score=round(phi, 4),
                        variety_match=round(m_v, 4),
                        credit_cad=round(credit, 2),
                        net_premium_cad=round(net, 2),
                        base_premium_cad=round(base_premium_cad, 2))
```

### 4.3 Worked behaviour (verified)

Base premium $4,000; `g* = 1600`; warming lifts site GDD from a counterfactual 1350 toward 1550.

| Scenario | `ΔY_pot` (t/ha) | `φ` | Credit | Net premium |
|---|---|---|---|---|
| Beneficial warming **+ adaptation** (variety matched, planting shifted) | +0.312 | 0.96 | **$73.59** | $3,926.41 |
| Same beneficial warming, **no adaptation** (wrong variety, no shift) | +0.312 | 0.02 | $1.62 | $3,998.38 |
| Warming **overshoots** optimum (GDD 1700→1950), fully adapted | −0.585 | 0.96 | **$0.00** | $4,000.00 |

The middle row is the point: the physical benefit exists in both of the first two rows, but only the grower who *acted* on it earns the credit. The third row confirms the safety property — no amount of adaptation manufactures a credit when warming is harmful; the attribution loading (Module 1) prices that case instead.

---

## 5. Data Flow & composition

A single pricing call threads the three modules with provenance held constant on each path:

```python
# Orchestration sketch (src/pricing/engine_pipeline.py)
from src.ingestion.effective_precip import seasonal_effective_precip
from src.engine.counterfactual_engine import (
    ProvenanceCube, attribute_risk)
from src.pricing.adaptation_credit import (
    compute_adaptation_credit, AdaptationEvidence)

def price_field(factual_cube, counter_cube, hazard_index_f, hazard_index_c,
                gdd_f, gdd_c, base_pure_premium, evidence, awc_headroom):
    # 1. Effective precip computed PER WORLD, never blended across provenance.
    eff_f = seasonal_effective_precip(factual_cube["pr"], awc_headroom)
    eff_c = seasonal_effective_precip(counter_cube["pr"], awc_headroom)

    # 2. Attribution loading from the two worlds' hazard tails.
    attr = attribute_risk(
        ProvenanceCube(hazard_index_f, "ERA5-Land+obsclim", "factual"),
        ProvenanceCube(hazard_index_c, "ISIMIP-counterclim", "counterfactual"))

    # 3. Base premium loaded for attributable climate risk.
    loaded = base_pure_premium * (1.0 + attr.loading)

    # 4. Adaptation credit (uses the SAME factual/counterfactual GDD split).
    credit = compute_adaptation_credit(loaded, gdd_f, gdd_c, evidence)

    return {
        "attribution_loading": attr.loading,
        "attributable_risk_ratio": attr.rr,
        "loaded_premium": round(loaded, 2),
        "adaptation_credit": credit.credit_cad,
        "net_premium": credit.net_premium_cad,
        "precip_efficiency_factual": float(eff_f["precip_efficiency"].mean()),
    }
```

Provenance isolation is visible in the shape of this function: `factual` and `counterfactual` inputs never touch except through fitted parameters and scalar GDD values; the effective-precipitation filter runs twice (once per world) rather than on a merged series; and the attribution engine actively refuses two inputs that share a `data_source`. The result is a price with a fully documented lineage — factual source, counterfactual source, attribution ratio, and the adaptation evidence behind any credit — which is exactly the audit trail OSFI E-23 model documentation requires.

### 5.1 Persistence

Attribution outputs land in the existing `climate_isimip_parallel` table (`attributable_risk_ratio`, `gev_shape_k`, `gev_scale_lambda`, `exceedance_prob`); adaptation credits attach to the contract row (extend `active_contracts` with `adaptation_credit_cad` and a JSON `adaptation_evidence` blob for auditability). Effective-precipitation seasonal totals extend `climate_indices_historical` with `effective_precip_mm` / `runoff_mm` / `precip_efficiency`, each carrying the source `data_source` tag unchanged.

---

## 6. Testing & validation hooks

Each module ships with property tests asserting the invariants that were checked during design:

- **Module 1:** `attribute_risk` raises `ProvenanceError` on shared/crossed provenance; `RR` and `loading` respect the clip bounds; `is_credit` iff `RR < 1`.
- **Module 2:** `0 ≤ effective ≤ total`, `runoff ≥ 0`, and effective depth is capped (a 80 mm event yields no more effective water than the 30 mm ceiling / AWC headroom allows).
- **Module 3:** credit is monotone non-decreasing in both `φ` and `ΔY_pot`; `C = 0` whenever `ΔY_pot ≤ 0`; `0 ≤ C ≤ η_cap·P_base`; `P_net ≥ f_floor·P_base`.

These belong in `tests/` alongside the existing `test_pipeline.py` and run in the same CI gate.

## Sources

- ISIMIP factual/counterfactual (`obsclim` / `counterclim`) protocol — [ISIMIP](https://www.isimip.org/protocol/)
- ERA5-Land reanalysis — [Copernicus CDS](https://cds.climate.copernicus.eu/)
- Coles (2001), *An Introduction to Statistical Modeling of Extreme Values* — GEV tail estimation.
- Effective rainfall concepts — FAO Irrigation & Drainage Paper 25 (Dastane), effective precipitation for crop water requirements.
- Internal: `docs/data_dictionary.md` (`climate_isimip_parallel`, `climate_indices_historical`), `src/ingestion/climate_adapter.py`, `src/engine/biological_engine.py`.
