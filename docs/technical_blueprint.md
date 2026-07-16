# FarmRisk.AI — Technical Blueprint

**Field-Level Climate Risk Management for the Ontario Agricultural Sector**
**Audience:** Architecture & quantitative engineering team
**Status:** Design blueprint · aligns to the in-repo parametric engine (`src/`, `docs/data_dictionary.md`)
**Date:** 2026-07-01

---

## 0. Architectural context — what this blueprint extends

This document is a forward design, not a greenfield proposal. The repository already implements a working parametric spine for winter wheat across three Ontario pilot units (Huron `ON-HUR`, Chatham-Kent `ON-CHK`, Perth `ON-PER`):

- A SQLite star schema rooted on `spatial_units`, with `historical_yields`, `climate_indices_historical`, `climate_isimip_parallel`, and `active_contracts` joined through `unit_id` (see `docs/data_dictionary.md`).
- A **non-linear compounding biological stress engine** (`src/engine/biological_engine.py`): GDD-driven phenology → daily heat × moisture interaction dose → bounded seasonal/asset `Y_loss`.
- A **detrended, non-stationary risk baseliner** (`src/analytics/risk_analyzer.py`): per-unit technological-trend removal, then CV / VaR(P10) / CVaR / catastrophic frequency on the forward-centred residual distribution.
- A **provenance contract** (`data_source`) enforcing strict separation of synthetic (`MOCK`) from real (`OMAFRA`, `ERA5-Land`) rows, and an ISIMIP factual/counterfactual attribution table feeding a climate-change pricing loading.

The four sections below specify how to (1) ingest ClimateData.ca and CanSIS as first-class real provenances alongside the existing ones, (2) compose the hazard, exposure, and vulnerability layers into a climate-adjusted 360° peril score, (3) validate with Canadian stakeholders through a basis-risk-anchored pilot, and (4) govern the platform against current Canadian responsible-AI and model-risk expectations.

Two engine rules from the project profile are load-bearing throughout and are treated as invariants: **non-stationarity** (never a naive historical mean; always a forward trend hook) and **provenance isolation** (never mix `data_source` values in a fit or a price).

---

## 1. Data Integration Framework

The integration goal is a single analysis-ready panel keyed on `(unit_id, crop_year)` (and, for the daily engine, an asset-level daily `series`), into which every external source is bias-corrected, spatially harmonized, temporally aligned, and provenance-tagged. We add two new real provenances to the existing contract: `ClimateData-CanDCS` for projected climate and `CanSIS-SLC` for soil/landscape traits.

### 1.1 Climate — ClimateData.ca (historical + projected)

**What we consume.** ClimateData.ca is the Environment and Climate Change Canada (ECCC) delivery portal for the Canadian Downscaled Climate Scenarios. Two products matter:

- **CanDCS-U6** — the univariate CMIP6 downscaling produced with **BCCAQv2** (Quantile Delta Mapping, a change-preserving quantile method) against the NRCANmet target grid. This is the direct CMIP6 successor to the CMIP5 scenarios and the workhorse for single-variable indices.
- **CanDCS-M6** — the newer *multivariate* downscaling, which preserves inter-variable dependence (e.g. temperature–precipitation co-behaviour). This matters for FarmRisk because our damage function is explicitly a **joint** heat × moisture interaction; a univariate product that decorrelates the two would systematically understate the compounding tail.

Both are delivered on a **~10 km grid** (≈6×10 km cells) across Canada, for **historical (1950–2014)** and **future (2015–2100)** periods, under the four SSP emissions scenarios **SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP5-8.5**, with the **10th/50th/90th percentiles of a 26-model ensemble**. Temporal aggregations are available at daily, monthly, seasonal, annual, and multi-year scales.

**How it maps into the schema.**

- The ensemble percentiles are not decoration — they are the native uncertainty band. We carry all three (P10/P50/P90) rather than collapsing to the median, so downstream pricing can quote a hazard confidence interval and the AIA/OSFI documentation (§4) can show model spread.
- The `scenario` string already threaded through `non_stationary_trend` in the asset config (e.g. `IPCC-SSP2-4.5`) becomes the join key to the ClimateData scenario axis. The engine's `temperature_slope_per_year` / `soil_moisture_slope_per_year` trend vector is **derived from** the CanDCS projection rather than hand-set: fit the localized slope of the relevant index over the projection horizon for the chosen SSP and write it back into the config's `non_stationary_trend`. This is exactly the "localized IPCC/NGFS parameter" hook the engine spec calls for.
- Season-aggregated indices (GDD base-0, flowering-window GDD, total/anomaly precipitation, consecutive dry days, heat-stress days >30 °C, frost days, SPEI, over-winter minimum, snow-cover days) land in `climate_indices_historical`-shaped rows tagged `data_source = 'ClimateData-CanDCS'`, coexisting with `ERA5-Land` observed rows under the same `UNIQUE(unit_id, crop_year, data_source)` discipline.

**Access & operational notes.**

- ClimateData.ca exposes gridded downloads and pre-computed indices; the underlying scenarios also flow through the Pacific Climate Impacts Consortium (PCIC) data portal. Build the ingestion adapter in `src/ingestion/` around whichever endpoint is stable at run time, and cache raw grids locally (NetCDF) before extraction — never re-hit the portal inside a model fit loop.
- **Bias-correction ordering matters.** CanDCS is already statistically downscaled and bias-corrected to NRCANmet. Do **not** re-bias-correct against ERA5-Land; instead treat ERA5-Land as the *observed* backbone (1950–present) and CanDCS as the *projected* extension, and splice them at the overlap with a delta-change / quantile-consistency check rather than a naive concatenation. Record the splice method as metadata for auditability.

### 1.2 Soil & Landscape — CanSIS (Canadian Soil Information Service)

**What we consume.** CanSIS (Agriculture and Agri-Food Canada) publishes the **Soil Landscapes of Canada (SLC) v3.2** at **1:1,000,000** scale: georeferenced soil polygons linked to a relational family of attribute tables — Component (CMP), Component Rating (CRT), Soil Names (SNT), Soil Layer (SLT), Landscape Segmentation (LST), Landform Extent/Definition (LET), and the Ecological Framework Table (EFT). The Ontario component, soil-name, and soil-layer tables were re-issued under enhanced v3.2 QC, with mineral soils now carrying attribute data to 100 cm depth — directly relevant to root-zone water accounting. Data is downloadable as FGDB, GeoJSON, and CSV via the AAFC repository and the federal Open Government Portal.

**How it maps into `spatial_units`.** The `spatial_units` table already reserves the exact traits SLC supplies. The soil ingestion adapter (`src/ingestion/`) resolves each unit centroid to its SLC polygon and derives:

| `spatial_units` column | SLC/CanSIS source | Engine role |
|---|---|---|
| `soil_texture_class` | SNT/SLT texture | modulates infiltration; sets moisture-deficit ramp shape |
| `soil_awc_mm` | SLT layer water-holding to 100 cm | the buffer that **delays** `moisture_deficit` onset in `biological_engine` |
| `soil_organic_carbon_pct` | SLT organic-carbon layer attribute | resilience / retention proxy |
| `drainage_class` | CMP/SNT drainage regime | waterlogging & over-winter survival gate |
| `agro_ecozone` | EFT ecological framework | portfolio grouping / diversification |
| `elevation_m` | SLC spatial reference layers | lapse-rate correction on downscaled temperature |

**Vulnerability semantics.** Soil is not just reference data — it is the physical reason two units with identical weather realize different losses. Concretely, `soil_awc_mm` should parameterize the `moisture_onset_frac`/`moisture_saturation_frac` thresholds in `CompoundingStressCalculator.resolve_thresholds()`: a high-AWC clay loam tolerates a longer dry spell before the deficit term engages, so the same `max_consecutive_dry_days` produces a smaller `Y_loss`. This is the mechanism that turns a generic drought hazard into a **unit-specific** vulnerability.

**Caveat to document, not hide.** SLC v3.2 is 1:1M — coarse relative to a field boundary. It defines *landscape-level* vulnerability, not sub-field variation. Where field-scale precision is required (and available), the design leaves a hook for Ontario Detailed Soil Survey polygons or grower-supplied soil tests to override the SLC default at the `unit_id` level, tagged with its own provenance. This coarseness is itself a basis-risk source and is surfaced in §3.

### 1.3 The harmonization layer

Four alignment problems, four explicit contracts:

1. **Spatial.** Everything resolves to a `unit_id` in `spatial_units`, which is the single geographic root. Climate grids are area-weighted (or centroid-extracted with an explicit `grid_offset_km`, exactly as the asset config's `basis_risk_note` already records) onto the unit; SLC polygons are majority/area-weighted onto the unit. All layers are reprojected to a common CRS before any join.
2. **Temporal.** Observed (ERA5-Land) and projected (CanDCS) are aligned on `crop_year` and on the *agronomic season window*, which the phenology tracker locates in **thermal time**, not fixed calendar dates — so a warm or delayed spring shifts the flowering window automatically and consistently across both provenances.
3. **Provenance.** Every ingested row carries `data_source`. The existing mandatory-filter rule extends unchanged: a fit or price pins each side (`OMAFRA` yields × `ERA5-Land` observed, or a named CanDCS scenario for forward runs). `MOCK` never enters a fit. This keeps the join from fanning out across co-resident provenances.
4. **Units & schema.** The imperial→metric contract already enforced for OMAFRA (fixed winter-wheat factors, no unit guessing) is the template: every adapter declares its raw units and conversion factors explicitly and writes only metric to the schema, inside a single rollback-on-error transaction under `PRAGMA foreign_keys = ON`.

---

## 2. Risk Modeling Logic — the 360° risk view

The "360°" claim means the score is the product of three independent layers — **hazard**, **exposure**, and **vulnerability** — combined through physically-motivated interactions and then adjusted for the fraction of risk attributable to climate change. This is deliberately *not* a peril ranking; it is a calibrated, monetizable peril score with an attached probability and an attribution.

```
 HAZARD                 VULNERABILITY              EXPOSURE
 (ClimateData /         (crop sensitivity ×        (planted area ×
  ERA5-Land indices)     CanSIS soil traits)        expected revenue)
      │                        │                        │
      ▼                        ▼                        │
  ┌─────────────────────────────────────────┐          │
  │  Compounding biological damage  Y_loss   │          │
  │  (heat × moisture interaction, phenology-│          │
  │   gated, non-stationary thresholds)      │          │
  └─────────────────────────────────────────┘          │
      │                                                 │
      ▼                                                 ▼
  ┌─────────────────────────────────────────────────────────┐
  │  Climate-adjusted peril score  =  E[Y_loss × exposure]   │
  │        × attributable-risk ratio (ISIMIP factual/counter)│
  └─────────────────────────────────────────────────────────┘
      │
      ▼
  Parametric trigger / tick / cap  →  premium  →  basis-risk score
```

### 2.1 Hazard layer

Hazard is the physical intensity of a peril, drawn from `climate_indices_historical` (observed, `ERA5-Land`) and its projected twin (`ClimateData-CanDCS`). The engine already distinguishes hazards that matter for winter wheat: flowering heat stress (`heat_stress_days_gt30`, the parametric index basis), drought (`spei_3month`, `max_consecutive_dry_days`, `min_soil_moisture_vol`), and winterkill (`overwinter_min_temp_c` buffered by `snow_cover_days`). Each hazard is characterized as a **distribution**, not a point — the GEV parameters (`gev_shape_k`, `gev_scale_lambda`) in `climate_isimip_parallel` describe the tail from which return periods and exceedance probabilities are read.

### 2.2 Vulnerability layer — the hazard × sensitivity interaction

This is the core of the request: move beyond "County A is riskier than County B" to *how much yield is lost when this hazard hits this crop on this soil.* Three ingredients:

- **Phenological gating.** Damage is scored in the flowering window located by GDD, so a heatwave that lands during flowering is catastrophic while the same heat in the vegetative phase is heavily attenuated (`non_flowering_sensitivity`). Crop-specific sensitivity is thus *temporal*, not a flat coefficient.
- **Non-linear compounding.** The dose function `heat_weight·h + moisture_weight·m + interaction_weight·(h·m)^α` deliberately makes the **interaction term dominate** (`interaction_weight = 4.0` vs marginal weights ~0.5–0.6). A hot-and-dry flowering day is far more damaging than the sum of a hot day and a dry day — this is the compounding shock the platform exists to price, and it is why a univariate climate product (§1.1) is insufficient.
- **Soil-modulated thresholds.** `soil_awc_mm` and `drainage_class` from CanSIS set where the moisture-deficit ramp begins, so identical weather yields different `Y_loss` per unit. Vulnerability is where hazard meets soil.

### 2.3 Climate-adjusted peril score

Two adjustments turn a stationary damage estimate into a forward-looking, climate-attributed score:

1. **Non-stationary thresholds.** `resolve_thresholds()` accepts a `trend_shift` from the `non_stationary_trend` vector (now sourced from CanDCS, §1.1): heat thresholds rise and moisture thresholds fall under warming/drying, so the *same physiology* is evaluated against a projected climate state at any target year. Aggregation is recency-weighted (`trend_weighted`, exponential half-life) so future-relevant seasons dominate calibration — never a flat historical mean.
2. **Attribution loading.** `climate_isimip_parallel` runs matched factual (`obsclim`) vs counterfactual (`counterclim`) worlds per GCM. The `attributable_risk_ratio = P_factual / P_counterfactual` quantifies the fraction of the hazard's exceedance probability caused by anthropogenic warming, and enters pricing as an explicit loading. This lets FarmRisk answer a question a yield-history model cannot: *how much of this premium is climate change?*

### 2.4 From peril score to parametric contract

The score closes the loop into `active_contracts`: the chosen `index_basis` (e.g. `flowering_heat_stress_index`) has a `trigger_threshold` where payout begins, a linear ramp at `tick_value_cad` per index unit, an `exit_threshold` at maximum, and a `max_payout_cad` cap. The **`basis_risk_score` [0–1]** — the residual mismatch between index payout and actual on-farm loss — is the single most important product-quality KPI and the bridge to §3.

### 2.5 Joint probability across perils

Individual perils are not independent: a drought year is often also a heat year, and both correlate with poor over-winter conditions the following season. Model the joint hazard distribution with a **copula** (the `engine/` folder is scoped for exactly this — copula distributions and joint probability functions), preserving the observed dependence structure so portfolio-level tail risk is not understated by a naive independence assumption. The multivariate CanDCS-M6 product feeds this directly by preserving inter-variable dependence in the projections.

---

## 3. Validation Strategy — a basis-risk-anchored proof of concept

### 3.1 The "missing middle" problem

Canadian AgTech adoption stalls between a compelling demo and a bankable product: the model works on synthetic data, but insurers won't underwrite and growers won't pay until performance is demonstrated on *their* fields against *their* losses, with a quantified error bar. The pilot exists to cross that gap by producing an auditable, stakeholder-legible evidence package — not another dashboard.

### 3.2 Pilot scope

Anchor the pilot on the three in-repo units (Huron, Chatham-Kent, Perth) and winter wheat, where the OMAFRA panel (2004–2024) and the schema already exist. This keeps the PoC cheap and reproducible while spanning real soil and climate heterogeneity.

- **Backtest.** For each historical year, compute the parametric payout the contract *would* have made and compare it to the realized OMAFRA yield anomaly. Report per-unit and pooled.
- **Out-of-sample discipline.** Calibrate thresholds on 2004–2019, test on 2020–2024, to avoid the in-sample overfit that kills credibility with actuaries.

### 3.3 Success metrics (pre-registered before results)

| Metric | What it proves | Target framing |
|---|---|---|
| **Basis risk** (`basis_risk_score`) | payout tracks actual loss | primary acceptance gate; agree a threshold with the insurer *before* the backtest |
| Hit rate / false-negative rate | trigger fires in true loss years | catastrophic-year recall is non-negotiable |
| Loss-ratio stability | premium adequacy across scenarios | supports the insurer's capital case |
| Attribution transparency | climate loading is defensible | required for ESG / disclosure narratives |
| Skill vs. baseline | beats a detrended-history benchmark (`risk_analyzer`) | the model must beat the null it already ships with |

### 3.4 Stakeholder cohorts

- **Insurance / reinsurance partners (FRFIs).** Their acceptance criterion is basis risk and capital efficiency, and their governance bar is OSFI E-23 (§4). Engage them as co-designers of the acceptance thresholds, not just reviewers — this is what converts a pilot into a distribution agreement.
- **Commercial growers & agronomists.** Their criterion is whether payouts arrive when they actually hurt. Recruit a small design-partner cohort in the three counties; use their ground-truth loss reports to independently audit `basis_risk_score`.
- **Public / research anchors.** OMAFRA, university agro-meteorology groups, and the ClimateData.ca/PCIC community lend methodological credibility and independent data.

### 3.5 Phasing

1. **Retrospective backtest** on existing OMAFRA + ERA5-Land (months 0–3): produce the basis-risk evidence pack.
2. **Shadow / paper-trading season** (one crop year): run live triggers with no capital at risk; reconcile against grower-reported outcomes.
3. **Limited live pilot** with a partner insurer on a capped book, with an agreed model-monitoring cadence.

Each phase has a go/no-go gate on the §3.3 metrics; a failed gate returns to calibration, never silently proceeds.

---

## 4. Safety & Ethics — alignment with Canadian responsible-AI expectations

The regulatory reality as of mid-2026 must be stated plainly, because it shapes what "compliance" means:

- **There is no in-force federal AI statute.** Bill C-27 — which bundled the Consumer Privacy Protection Act, a tribunal act, and the **Artificial Intelligence and Data Act (AIDA)** — died when Parliament was prorogued in January 2025 and was not revived after the subsequent election. AIDA is **not law**. Signals point to AI regulation being pursued separately from privacy reform in future.
- **Privacy is still governed by PIPEDA** (2000). Design to PIPEDA now, and to the *direction* of the proposed CPPA (consent, data minimization, transparency, a right to explanation) so a future statute is a small delta, not a rebuild.
- **The Treasury Board Directive on Automated Decision-Making + Algorithmic Impact Assessment (AIA)** binds *federal government* systems, not a private B2B SaaS. But it is the most concrete Canadian responsible-AI framework available, and adopting its four-tier impact model and completing an AIA-style assessment voluntarily is the strongest available signal of good faith to partners and regulators.
- **OSFI Guideline E-23 (Model Risk Management)** is the binding constraint that actually reaches FarmRisk. Finalized 11 September 2025 and **effective 1 May 2027**, it applies to all models — explicitly including AI/ML — used by federally regulated financial institutions, and it names property & casualty insurers as FRFIs. Any insurer that deploys FarmRisk's scores inherits an E-23 obligation, so the platform must ship E-23-ready model documentation, lifecycle controls, and monitoring as a *product feature*, not an afterthought.

### 4.1 Transparency & explainability

- **Documented lineage end to end.** Every score traces to named provenances (`OMAFRA`, `ERA5-Land`, `ClimateData-CanDCS`, `CanSIS-SLC`), the scenario/SSP used, the trend vector applied, and the threshold shift — the `data_source` contract already makes this auditable at the row level.
- **Physical, not black-box.** The damage function is a parameterized biological model with inspectable thresholds and interaction terms, not an opaque network. This is a compliance asset: an actuary can read *why* a payout fired.
- **Uncertainty is surfaced, not hidden.** Carry the CanDCS 10/50/90 ensemble band and the GCM spread into every quoted score; report `basis_risk_score` on every contract.

### 4.2 Model risk governance (E-23-aligned)

Implement a model lifecycle proportionate to risk: an inventory of every model in `src/engine`, independent validation of the calibration, versioned parameter sets, out-of-sample backtesting (§3), ongoing performance monitoring with drift alerts (non-stationarity means yesterday's calibration decays by design), and documented human oversight of any automated payout decision. Keep `MOCK` synthetic data strictly quarantined from any fit or price — the provenance rule is also a model-risk control.

### 4.3 Data security & privacy

- **Data minimization.** Field boundaries and yields are commercially sensitive and can be personal information when tied to an identifiable farm operator; collect only what the model needs and default to aggregated `unit_id` resolution.
- **PIPEDA baseline.** Meaningful consent for grower data, purpose limitation, retention limits, encryption in transit and at rest, access controls and audit logs, and Canadian data residency where partners require it.
- **Grower data rights.** Contractual clarity that growers' data is not silently repurposed; support export and deletion in line with the CPPA direction.

### 4.4 Fairness

Guard against a model that systematically under-serves smaller operations or specific soil regions (coarse SLC data could bias certain landscapes). Monitor basis-risk *distribution* across unit types, not just its average, and treat a fairness regression as a go/no-go failure in §3.

---

## Appendix A — External data sources

| Source | Product | Resolution / scope | Format / access | Provenance tag |
|---|---|---|---|---|
| ClimateData.ca (ECCC) | CanDCS-U6 (BCCAQv2/QDM) & CanDCS-M6 | ~10 km grid; 1950–2014 hist, 2015–2100 proj; SSP1-2.6/2-4.5/3-7.0/5-8.5; 26-model P10/P50/P90 | gridded download / PCIC portal (NetCDF) | `ClimateData-CanDCS` |
| ERA5-Land | Reanalysis climate indices | observed backbone | (existing adapter) | `ERA5-Land` |
| CanSIS / AAFC | Soil Landscapes of Canada v3.2 | 1:1M; Ontario QC-updated to 100 cm | FGDB / GeoJSON / CSV via Open Government Portal | `CanSIS-SLC` |
| OMAFRA | Winter-wheat yield panel | county × year, 2004–2024 | CSV (existing loader) | `OMAFRA` |
| ISIMIP | Factual/counterfactual GCM runs | attribution ensemble | (existing) | per-model |

## Appendix B — Regulatory reference (as of mid-2026)

| Instrument | Binding on FarmRisk? | Status | Implication |
|---|---|---|---|
| Bill C-27 / AIDA | — | **Died Jan 2025** (prorogation); not revived | No federal AI statute; design to principles, not a nonexistent law |
| PIPEDA | Yes (privacy) | In force (2000) | Baseline privacy compliance; anticipate CPPA direction |
| TBS Directive on ADM + AIA | Not directly (federal-gov scope) | In force for gov systems | Adopt voluntarily as best-practice signal |
| OSFI Guideline E-23 (Model Risk Management) | Via insurer partners (FRFIs incl. P&C) | Final 11 Sep 2025; **effective 1 May 2027** | Ship E-23-ready model docs & lifecycle controls as a product feature |

---

## Sources

- [CMIP6 statistically downscaled climate datasets — ECCC](https://climate-scenarios.canada.ca/?page=CMIP6-statistical-downscaling)
- [Intro to CanDCS-M6 — ClimateData.ca](https://climatedata.ca/resource/intro-to-candcs-m6/)
- [About CanDCS-U6 — ClimateData.ca](https://climatedata.ca/about-candcs-u6/)
- [Our Data — ClimateData.ca](https://climatedata.ca/about/our-data/)
- [Soil Landscapes of Canada v3.2 — CanSIS/AAFC](https://sis.agr.gc.ca/cansis/nsdb/slc/v3.2/index.html)
- [SLC v3.2 Ontario updates — AAFC](https://sis.agr.gc.ca/cansis/nsdb/slc/v3.2/change.html)
- [Soil Landscapes of Canada v3.2 — Open Government Portal](https://open.canada.ca/data/en/dataset/5ad5e20c-f2bb-497d-a2a2-440eec6e10cd)
- [Directive on Automated Decision-Making — TBS Canada](https://www.tbs-sct.canada.ca/pol/doc-eng.aspx?id=32592)
- [Algorithmic Impact Assessment tool — Canada.ca](https://www.canada.ca/en/government/system/digital-government/digital-government-innovations/responsible-use-ai/algorithmic-impact-assessment.html)
- [Bill C-27 — LEGISinfo, Parliament of Canada](https://www.parl.ca/legisinfo/en/bill/44-1/c-27)
- [Guideline E-23 – Model Risk Management (2027) — OSFI](https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/guideline-e-23-model-risk-management-2027)
- [OSFI releases final Guideline E-23 — Blakes](https://www.blakes.com/insights/osfi-releases-final-guideline-e-23-for-model-risk-management-and-ai-use-by-frfis/)
