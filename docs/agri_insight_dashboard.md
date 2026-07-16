# FarmRisk.AI — Agricultural Insight Dashboard

**Scope:** Southwestern-Ontario winter-wheat pilot (Huron `ON-HUR`, Chatham-Kent `ON-CHK`, Perth `ON-PER`)
**Audience:** Project manager / executive review
**Backing data:** `spatial_units`, `historical_yields` (OMAFRA), `climate_indices_historical`, `data/risk_baseline.json`

---

## 1. Spatial intelligence — who the hubs are, and why the soil matters

All three pilot counties sit in the **Mixedwood Plains** ecozone of Southwestern Ontario, Canada's most productive field-crop belt. They are all serious agricultural hubs, but they play different roles:

- **Chatham-Kent (312,000 arable ha)** — the largest land base and the warmest, southernmost site. It is the region's **soybean and corn powerhouse**, with among the highest soybean yields in the province. Its heavy **Clay Loam** holds a lot of water (≈205 mm plant-available), which is a buffer in dry years — but its poor drainage makes it the most exposed to wet-year and waterlogging losses. In our model it also carries the **highest yield volatility** (CV 8.3%), i.e. the biggest swings between good and bad years.
- **Huron (268,000 arable ha)** — a top-tier **corn and mixed-grain** county (one of Ontario's highest corn yields). Its **Silt Loam** is close to the textbook ideal: it drinks in rain, holds moisture well, and drains enough to avoid waterlogging. Moderate, well-behaved risk (CV 6.6%).
- **Perth (224,000 arable ha)** — a strong **corn-plus-livestock** county (a lot of the corn feeds barns and silage). Its balanced **Loam** gives it the **most stable, highest expected yields** in the pilot (CV 6.1%, expected winter-wheat yield 6.70 t/ha).

**Why Silt Loam / Clay Loam are ideal for winter wheat and corn — in plain terms.** Think of soil as a sponge sitting on a drain. A crop wants a sponge that holds enough water to get through a dry spell, but a drain good enough that roots don't sit in a puddle and rot.

- **Silt Loam (Huron)** is the "just right" sponge: fine enough to hold a large reserve of water for the plant, loose enough to let excess drain and let roots breathe. That combination is exactly what corn needs through its thirsty summer and what winter wheat needs to establish in the fall and finish in early summer.
- **Clay Loam (Chatham-Kent)** is a bigger sponge — it holds even more water, which is a real advantage in drought years and part of why the area posts big soybean and corn numbers. The trade-off is drainage: in a wet spring it stays saturated longer, which can delay planting and stress roots.
- Both soils are also **naturally fertile and high in organic matter** (our data shows 3–4% soil organic carbon), so they hold nutrients well and stay resilient — the agronomic equivalent of a strong, stable foundation.

The bottom line for the platform: **weather is shared across the region, but soil is what makes each county's risk different.** That is precisely why FarmRisk prices risk per unit, not per region — Chatham-Kent's clay tolerates a longer dry spell than Perth's loam before yield is hurt.

---

## 2. Interactive dashboard (Streamlit)

**File:** `src/dashboard/streamlit_dashboard.py`

What it does:

- **Interactive map** of the three counties (OpenStreetMap tiles, no API key), markers sized by arable area, with the selected county highlighted.
- **County selector** in the sidebar — picking a county instantly refreshes its key facts (arable area, soil texture, drainage, plant-available water, soil organic carbon, dominant crop, agro-ecozone) and its risk KPIs (expected yield, volatility, 1-in-10 shortfall, worst year).
- **Comparative crop chart** — grouped bars of **Corn, Winter Wheat, Soybeans** across the three counties, toggleable between planted area and yield, with the selected county emphasised.

Run it:

```bash
pip install streamlit plotly pandas
streamlit run src/dashboard/streamlit_dashboard.py -- --db data/farmrisk.db
```

Data honesty: **winter wheat and all soil/spatial facts are read live from the database** (OMAFRA provenance). Corn and soybean county figures are representative OMAFRA-scale values held in the code and clearly flagged in the UI; swap in the authoritative [Ontario field-crop estimates by county](https://data.ontario.ca/dataset/ontario-field-crop-area-and-production-estimates-by-county) to make every crop live (one function to point at the CSV).

---

## 3. Visualization strategy for climate risk

**File:** `src/analytics/climate_risk_viz.py` (Plotly, interactive HTML) · static preview: `docs/figures/huron_climate_risk_preview.png`

For a county like **Huron**, two complementary views answer "what threats are coming, and when":

1. **Hazard-intensification heatmap** (best for *breadth over time*). Rows are the perils (flowering heat-stress days, longest dry spell, drought severity, soil-moisture deficit, over-winter kill risk); columns are years to 2050; colour is **severity as a z-score against today's normal**. In one glance you see which threats are drifting into the "unusual and dangerous" zone and roughly when. In the preview, heat, drought and soil-moisture deficit turn red after 2024 — while over-winter kill risk *cools* (greens), because a warming climate reduces winterkill. That asymmetry is exactly the nuance a single risk score would hide.

2. **Threat time-series** (best for *magnitude and thresholds*). Flowering heat-stress days and drought severity plotted over time, with the observed record and projected horizon visually split and the **parametric design threshold** drawn in. This is the view that shows, e.g., heat-stress days rising from ~7/yr today toward ~13/yr by 2050 and crossing the level where payouts trigger.

Why these two: a **heatmap** compresses many perils into a single scannable grid (good for the "which risks, when" question); a **time-series** preserves the actual numbers and the trigger threshold (good for the "how bad, and does it breach our contract" question). Together they cover both breadth and depth.

Generate the interactive report:

```bash
pip install plotly pandas
python -m src.analytics.climate_risk_viz --county Huron --horizon 2050 \
    --out docs/figures/huron_climate_risk.html
```

Until the downscaled CanDCS ingest (`ingestion/climate_adapter`) is loaded, the post-2024 years are **SSP2-4.5 trend projections** and are labelled as such; once real projected rows exist, the same figures use them automatically.

---

## 4. Executive summary — the top 3 KPIs to monitor

These three map directly to what the model can measure and to the two things a project manager actually cares about: *will the crop succeed*, and *is our risk product any good*.

1. **Climate-adjusted yield volatility — detrended CV (%)**
   *What it is:* the size of year-to-year yield swings after stripping out the steady technology gain, so it isolates **climate-driven** risk. *Why it's #1:* it is the single cleanest read on crop-success risk and it is comparable across counties. *Watch:* Chatham-Kent (8.3%) runs ~35% more volatile than Perth (6.1%) — the portfolio's risk concentration. Rising CV over time is the early-warning signal of a destabilising climate.

2. **1-in-10 downside — Value-at-Risk shortfall (% of expected yield)**
   *What it is:* the expected yield loss in a bad-but-plausible (1-in-10) year, with its tail companion CVaR for the truly catastrophic decile. *Why it matters:* this is the number that sizes capital, premiums and grower exposure — it turns "risk" into a dollar figure. *Watch:* pilot VaR shortfalls sit around 5–7% today; the KPI is whether the projected climate pushes them upward.

3. **Basis risk score (0–1) — the product-quality KPI**
   *What it is:* how tightly the parametric payout tracks the grower's actual on-farm loss (0 = perfect, 1 = disconnected). *Why it's essential:* a parametric product that pays when farmers *don't* lose (or fails to pay when they *do*) will not be bought or renewed — this is the KPI that decides whether the whole venture is bankable, and it is the one insurers and growers will judge you on. *Watch:* keep it low and stable across counties; a fairness red flag is basis risk that is systematically worse for one soil type or county.

Supporting metrics worth surfacing but secondary: **attributable-risk ratio** (how much of the risk is climate change, for the disclosure/ESG narrative), **flowering heat-stress days vs. design threshold** (the live trigger proximity), and **loss-ratio stability** across scenarios (premium adequacy).

---

## Files delivered

| File | Purpose |
|---|---|
| `src/dashboard/streamlit_dashboard.py` | Interactive Streamlit dashboard (map, county facts, crop comparison) |
| `src/analytics/climate_risk_viz.py` | Plotly climate-risk report (heatmap + time-series) per county |
| `docs/figures/huron_climate_risk_preview.png` | Static preview of the Huron climate-risk views |
| `docs/figures/spatial_units_map.png` | Study-site distribution map (prior deliverable) |

## Sources

- [Ontario field-crop area & production estimates by county — data.ontario.ca](https://data.ontario.ca/dataset/ontario-field-crop-area-and-production-estimates-by-county)
- [Agriculture and food statistics: field crops — Ontario](https://www.ontario.ca/document/agriculture-and-food-statistics/field-crops)
- [Estimated areas, yield, production of principal field crops — Statistics Canada (Table 32-10-0359-01)](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=3210035901)
