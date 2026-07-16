"""
FarmRisk.AI — Ontario & Canada Agricultural Intelligence Hub (Streamlit).

A comparative-intelligence dashboard: it emphasises **performance and market
flow** over raw hierarchy, and deliberately avoids plotting global and regional
magnitudes on the same axis (which creates misleading scale disparity). Sidebar
navigation:

  * 🌍 Global Rank      — Canada's world standing as *rank cards* (e.g. "#3 wheat
                          exporter"), not a global-vs-regional chart.
  * 🇨🇦 National         — a TREEMAP of the World → Canada → Ontario production
                          contribution (branchvalues='total', areas ∝ tonnes).
  * 🏆 County Performance — horizontal-bar benchmark of every Ontario county per
                          crop, with the Ontario provincial-average line overlaid.
  * 🔀 Trade Dynamics    — Sankey diagrams contrasting export-heavy grains with
                          import-heavy fresh produce.
  * 📍 Regional          — the county detail view (soil, yields, risk KPIs).
  * 🎓 Sector Guide      — why Ontario is a powerhouse + trade-dynamics tooltips.

Data provenance
---------------
LIVE from ``data/farmrisk.db`` (exact): ``spatial_units`` traits, winter-wheat
area/yield/production (OMAFRA), ``data/risk_baseline.json`` KPIs.
REFERENCE (curated public statistics, tagged in ``DATA_SOURCES``): global/national
production, Canada's ranks, export/import & provincial-average figures. See
``docs/agri_data_linkage.md`` to replace each with a live StatCan/OMAFRA feed.

Run
---
    pip install streamlit plotly pandas
    streamlit run src/dashboard/streamlit_dashboard.py -- --db data/farmrisk.db
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"
DEFAULT_RISK_JSON = DATA_DIR / "risk_baseline.json"

# --------------------------------------------------------------------------- #
# Curated reference statistics (public sources; tagged in DATA_SOURCES).
# --------------------------------------------------------------------------- #

# World production, million tonnes (USDA/FAO scale, recent crop year).
GLOBAL_PRODUCTION_MT: Dict[str, float] = {
    "Corn": 1220.0, "Soybeans": 395.0, "Wheat": 795.0, "Canola": 88.0,
}

# Ontario production (t) and Ontario's share of the Canadian total (%).
# StatCan 32-10-0359, 2022. Canada totals are derived so the share is exact.
ONTARIO_PRODUCTION_T: Dict[str, float] = {
    "Corn": 9_440_801, "Soybeans": 3_996_015, "Winter Wheat": 2_227_872,
}
ONTARIO_SHARE_OF_CANADA_PCT: Dict[str, float] = {
    "Corn": 64.9, "Soybeans": 61.1, "Winter Wheat": 82.5, "Greenhouse vegetables": 61.8,
}

# Canada's global standing (rank cards).
CANADA_GLOBAL_RANK: Dict[str, Tuple[str, str]] = {
    "Canola":   ("#1", "producer and exporter in the world"),
    "Wheat":    ("#3", "largest exporter (behind Russia & the EU); ~6th producer"),
    "Soybeans": ("~7th", "largest producer (Brazil & the US dominate)"),
    "All food": ("#5", "largest exporter of food & ag (6th-largest importer)"),
}

# Share of Canadian production exported (%).
EXPORT_SHARE_PCT: Dict[str, float] = {
    "Canola": 90, "Pulses": 95, "Wheat": 75, "Soybeans": 65, "Corn": 20,
}

# --- Trade Sankey inputs --------------------------------------------------- #
# Canadian production by commodity (Mt) for the export/domestic split.
CANADA_CROP_PROD_MT: Dict[str, float] = {
    "Canola": 20.0, "Wheat": 35.0, "Corn": 15.0, "Soybeans": 7.0,
}
# Import dependence of fresh produce (%): most is bought from abroad.
PRODUCE_IMPORT_PCT: Dict[str, float] = {
    "Fresh vegetables": 75, "Fresh fruit": 80,
}

# --- Benchmarking: Ontario provincial-average yields (bu/ac) --------------- #
# Representative provincial averages so county performance can be judged against
# the province (our SW counties sit on some of Ontario's best land).
ONTARIO_AVG_YIELD_BU_AC: Dict[str, float] = {
    "Corn": 170.0, "Soybeans": 48.0, "Winter Wheat": 85.0,
}

# Representative corn/soybean county figures (planted ha, yield bu/ac). Winter
# wheat is LIVE from the DB.
CROP_REFERENCE: Dict[str, Dict[str, Dict[str, float]]] = {
    "Huron":        {"Corn": {"area_ha": 62000, "yield_bu_ac": 205},
                     "Soybeans": {"area_ha": 68000, "yield_bu_ac": 50}},
    "Chatham-Kent": {"Corn": {"area_ha": 55000, "yield_bu_ac": 190},
                     "Soybeans": {"area_ha": 95000, "yield_bu_ac": 53}},
    "Perth":        {"Corn": {"area_ha": 58000, "yield_bu_ac": 195},
                     "Soybeans": {"area_ha": 42000, "yield_bu_ac": 49}},
}
BU_AC_TO_T_HA: Dict[str, float] = {
    "Corn": 0.0627, "Soybeans": 0.0673, "Winter Wheat": 0.0672511,
}
CROP_COLORS = {"Corn": "#e6a817", "Winter Wheat": "#8c6d1f", "Soybeans": "#2e8b57"}

DATA_SOURCES: Dict[str, str] = {
    "Ontario production & share of Canada (corn/soy/winter wheat, 2022)":
        "https://www150.statcan.gc.ca/n1/pub/96-325-x/2021001/article/00006-eng.htm",
    "StatCan field-crop table (32-10-0359-01)":
        "https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=3210035901",
    "Ontario field-crop estimates by county (OMAFRA / data.ontario.ca)":
        "https://data.ontario.ca/dataset/ontario-field-crop-area-and-production-estimates-by-county",
    "Canada wheat export ranking (3rd, 2024-25)":
        "https://www.cbc.ca/news/canada/calgary/canada-wheat-exports-world-1.7365457",
    "Canada agri-food trade / export & import dependence":
        "https://foodpolicyforcanada.info.yorku.ca/backgrounder/problems/reliance-on-exports/",
}


# --------------------------------------------------------------------------- #
# Data access (cached)
# --------------------------------------------------------------------------- #

def _parse_db_arg() -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args.db


@st.cache_data(show_spinner=False)
def load_spatial_units(db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql(
            "SELECT unit_id, unit_code, county_name, centroid_lat, centroid_lon, "
            "elevation_m, soil_texture_class, soil_awc_mm, soil_organic_carbon_pct, "
            "drainage_class, arable_area_ha, agro_ecozone FROM spatial_units "
            "ORDER BY unit_id",
            conn,
        )


@st.cache_data(show_spinner=False)
def load_winter_wheat(db_path: str, since_year: int = 2020) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql(
            "SELECT s.county_name, AVG(h.planted_area_ha) AS area_ha, "
            "AVG(h.yield_t_ha) AS yield_t_ha, AVG(h.production_t) AS production_t "
            "FROM historical_yields h JOIN spatial_units s ON s.unit_id = h.unit_id "
            "WHERE h.data_source = 'OMAFRA' AND h.crop_year >= ? "
            "GROUP BY s.unit_id ORDER BY s.unit_id",
            conn, params=(since_year,),
        )
    df["yield_bu_ac"] = df["yield_t_ha"] / BU_AC_TO_T_HA["Winter Wheat"]
    return df


@st.cache_data(show_spinner=False)
def load_winter_wheat_timeseries(db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql(
            "SELECT s.county_name, h.crop_year, h.yield_t_ha, h.production_t "
            "FROM historical_yields h JOIN spatial_units s ON s.unit_id = h.unit_id "
            "WHERE h.data_source = 'OMAFRA' ORDER BY s.county_name, h.crop_year",
            conn,
        )


@st.cache_data(show_spinner=False)
def load_risk_baseline(path: str) -> Dict[str, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    return {c["county_name"]: c for c in json.loads(p.read_text()).get("counties", [])}


# --------------------------------------------------------------------------- #
# Derived frames
# --------------------------------------------------------------------------- #

def county_crop_table(wheat: pd.DataFrame) -> pd.DataFrame:
    """Per-county area/yield/production for Corn, Soybeans (representative) & wheat (live)."""
    rows = []
    wheat_idx = wheat.set_index("county_name")
    for county, crops in CROP_REFERENCE.items():
        for crop, v in crops.items():
            yield_t_ha = v["yield_bu_ac"] * BU_AC_TO_T_HA[crop]
            rows.append({"county_name": county, "crop": crop, "area_ha": v["area_ha"],
                         "yield_bu_ac": v["yield_bu_ac"], "yield_t_ha": yield_t_ha,
                         "production_t": v["area_ha"] * yield_t_ha})
        if county in wheat_idx.index:
            w = wheat_idx.loc[county]
            rows.append({"county_name": county, "crop": "Winter Wheat",
                         "area_ha": float(w["area_ha"]),
                         "yield_bu_ac": float(w["yield_bu_ac"]),
                         "yield_t_ha": float(w["yield_t_ha"]),
                         "production_t": float(w["production_t"])})
    return pd.DataFrame(rows)


def canada_total_t(crop: str) -> float:
    key = "Winter Wheat" if crop == "Winter Wheat" else crop
    return ONTARIO_PRODUCTION_T[key] / (ONTARIO_SHARE_OF_CANADA_PCT[key] / 100.0)


def treemap_chain(crop: str) -> Tuple[list, list, list]:
    """(labels, parents, values) for a World → Canada → Ontario treemap.

    Stops at Ontario (counties are benchmarked separately) so only three
    magnitudes share the view. branchvalues='total' keeps areas ∝ tonnes.
    """
    world_crop = "Wheat" if crop == "Winter Wheat" else crop
    world_t = GLOBAL_PRODUCTION_MT[world_crop] * 1e6
    canada_t = canada_total_t(crop)
    ontario_t = ONTARIO_PRODUCTION_T["Winter Wheat" if crop == "Winter Wheat" else crop]
    labels = ["World", "Canada", "Ontario", "Rest of world", "Rest of Canada"]
    parents = ["", "World", "Canada", "World", "Canada"]
    values = [world_t, canada_t, ontario_t,
              max(world_t - canada_t, 0.0), max(canada_t - ontario_t, 0.0)]
    return labels, parents, values


# --------------------------------------------------------------------------- #
# Small UI helpers
# --------------------------------------------------------------------------- #

def tooltip(title: str, body: str) -> None:
    with st.expander(f"💡 {title}"):
        st.markdown(body)


def sources_panel(keys: Optional[List[str]] = None) -> None:
    with st.expander("📚 Data sources"):
        items = DATA_SOURCES.items() if keys is None else [
            (k, DATA_SOURCES[k]) for k in keys if k in DATA_SOURCES]
        for label, url in items:
            st.markdown(f"- [{label}]({url})")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #

def page_global_rank() -> None:
    st.header("🌍 Global Rank — Canada's world standing")
    st.markdown(
        "Global and regional volumes differ by three orders of magnitude, so we "
        "report Canada's world position as **rank cards** rather than forcing it "
        "onto a chart with county data (which would render the regional bars "
        "invisible)."
    )
    cols = st.columns(len(CANADA_GLOBAL_RANK))
    for col, (crop, (rank, note)) in zip(cols, CANADA_GLOBAL_RANK.items()):
        col.metric(crop, rank, help=note)
        col.caption(note)

    st.subheader("How export-oriented is each Canadian crop?")
    df = (pd.DataFrame({"crop": list(EXPORT_SHARE_PCT),
                        "exported_pct": list(EXPORT_SHARE_PCT.values())})
          .sort_values("exported_pct"))
    fig = px.bar(df, x="exported_pct", y="crop", orientation="h",
                 range_x=[0, 100], color="exported_pct", color_continuous_scale="YlGn",
                 labels={"exported_pct": "% of production exported", "crop": ""})
    fig.update_layout(height=320, coloraxis_showscale=False,
                      margin={"l": 10, "r": 10, "t": 10, "b": 10})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("This is a single-scale (%) view — safe to plot. Absolute volumes "
               "live in the National treemap; performance lives in County "
               "Performance. Each scale gets its own view.")
    sources_panel(["Canada wheat export ranking (3rd, 2024-25)",
                   "Canada agri-food trade / export & import dependence"])


def page_national() -> None:
    st.header("🇨🇦 National — production contribution (treemap)")
    st.markdown(
        "A treemap with `branchvalues='total'` sizes each rectangle by **actual "
        "production**, so you see Canada's slice of the world and Ontario's slice "
        "of Canada at true scale — without the tiny-slice problem a sunburst hits "
        "at these magnitudes."
    )
    s = ONTARIO_SHARE_OF_CANADA_PCT
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Corn", f"{s['Corn']:.0f}%", help="Ontario's share of Canadian grain corn (2022)")
    c2.metric("Soybeans", f"{s['Soybeans']:.0f}%", help="Ontario's share of Canadian soybeans (2022)")
    c3.metric("Winter wheat", f"{s['Winter Wheat']:.0f}%", help="Ontario's share of Canadian winter wheat (2022)")
    c4.metric("Greenhouse veg", f"{s['Greenhouse vegetables']:.0f}%", help="Ontario's share of Canadian greenhouse vegetable area")

    crop = st.selectbox("Crop", ["Corn", "Soybeans", "Winter Wheat"])
    labels, parents, values = treemap_chain(crop)
    fig = go.Figure(go.Treemap(
        labels=labels, parents=parents, values=values, branchvalues="total",
        marker=dict(colors=values, colorscale="YlGn"),
        texttemplate="<b>%{label}</b><br>%{value:,.0f} t<br>%{percentParent:.1%} of parent",
        hovertemplate="<b>%{label}</b><br>%{value:,.0f} t<extra></extra>",
    ))
    fig.update_layout(height=460, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    st.plotly_chart(fig, use_container_width=True)
    if crop == "Winter Wheat":
        st.caption("For winter wheat the 'World' rectangle is total world wheat "
                   "(all types); Canada & Ontario are winter wheat.")

    st.subheader("Ontario vs. rest of Canada")
    rows = []
    for c in ("Corn", "Soybeans", "Winter Wheat"):
        ont, can = ONTARIO_PRODUCTION_T[c], canada_total_t(c)
        rows += [{"crop": c, "region": "Ontario", "t": ont},
                 {"crop": c, "region": "Rest of Canada", "t": can - ont}]
    fig = px.bar(pd.DataFrame(rows), x="crop", y="t", color="region", barmode="stack",
                 color_discrete_map={"Ontario": "#d73027", "Rest of Canada": "#8aa0b8"},
                 labels={"t": "Production (tonnes)", "crop": ""})
    fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    st.plotly_chart(fig, use_container_width=True)
    sources_panel(["Ontario production & share of Canada (corn/soy/winter wheat, 2022)",
                   "StatCan field-crop table (32-10-0359-01)"])


def page_county_performance(county_tbl: pd.DataFrame) -> None:
    st.header("🏆 County Performance — benchmark vs the provincial average")
    st.markdown(
        "Each crop compares the pilot counties **side by side on yield** (the fair "
        "performance metric), with a dashed line at the **Ontario provincial "
        "average**. Bars to the right of the line beat the province."
    )
    metric = st.radio("Benchmark metric", ["Yield (bu/ac)", "Production (tonnes)"],
                      horizontal=True)
    ycol = "yield_bu_ac" if metric.startswith("Yield") else "production_t"

    cols = st.columns(3)
    for col, crop in zip(cols, ("Corn", "Soybeans", "Winter Wheat")):
        sub = county_tbl[county_tbl["crop"] == crop].sort_values(ycol)
        bar_color = CROP_COLORS[crop]
        fig = go.Figure(go.Bar(
            x=sub[ycol], y=sub["county_name"], orientation="h",
            marker_color=bar_color,
            text=[f"{v:,.0f}" for v in sub[ycol]], textposition="auto",
        ))
        if ycol == "yield_bu_ac":
            avg = ONTARIO_AVG_YIELD_BU_AC[crop]
            fig.add_vline(x=avg, line_dash="dash", line_color="#d73027", line_width=2)
            fig.add_annotation(x=avg, y=1.08, yref="paper", showarrow=False,
                               text=f"ON avg {avg:.0f}", font=dict(color="#d73027", size=11))
        else:
            avg = float(sub[ycol].mean())
            fig.add_vline(x=avg, line_dash="dash", line_color="#d73027", line_width=2)
            fig.add_annotation(x=avg, y=1.08, yref="paper", showarrow=False,
                               text="county avg", font=dict(color="#d73027", size=11))
        fig.update_layout(title=crop, height=300, xaxis_title=metric,
                          margin={"l": 10, "r": 10, "t": 50, "b": 30})
        col.plotly_chart(fig, use_container_width=True)

    if ycol == "yield_bu_ac":
        st.caption("Provincial-average lines are representative Ontario yields "
                   "(OMAFRA scale). Our Southwestern counties sit on premium land, "
                   "so they typically clear the provincial bar — the gap *is* the "
                   "performance signal.")
    sources_panel(["Ontario field-crop estimates by county (OMAFRA / data.ontario.ca)"])


def page_trade() -> None:
    st.header("🔀 Trade Dynamics — export-heavy grains vs import-heavy produce")
    st.markdown(
        "Two Sankeys, one story: Canada **ships out** most of its bulk grain and "
        "**brings in** most of its fresh produce. The width of each flow is its "
        "volume/share."
    )
    left, right = st.columns(2)

    # --- Grains: production -> export / domestic --------------------- #
    with left:
        st.subheader("Grains & oilseeds — production → market")
        crops = list(CANADA_CROP_PROD_MT)
        node_labels = crops + ["Exported", "Domestic use"]
        exp_idx, dom_idx = len(crops), len(crops) + 1
        src, tgt, val, lcolor = [], [], [], []
        for i, c in enumerate(crops):
            prod = CANADA_CROP_PROD_MT[c]
            ex = EXPORT_SHARE_PCT.get(c, 50) / 100.0
            src += [i, i]; tgt += [exp_idx, dom_idx]
            val += [prod * ex, prod * (1 - ex)]
            lcolor += ["rgba(46,139,87,0.45)", "rgba(140,160,184,0.45)"]
        node_colors = ["#e6a817", "#8c6d1f", "#c98a3a", "#2e8b57", "#2e8b57", "#8aa0b8"]
        fig = go.Figure(go.Sankey(
            node=dict(label=node_labels, color=node_colors, pad=18, thickness=16),
            link=dict(source=src, target=tgt, value=val, color=lcolor),
        ))
        fig.update_layout(height=380, margin={"l": 5, "r": 5, "t": 10, "b": 10})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Flow width = Mt. Canola ~90% and wheat ~75% leave the country; "
                   "corn is largely domestic feed/ethanol.")

    # --- Produce: import / domestic -> consumption ------------------- #
    with right:
        st.subheader("Fresh produce — supply → consumption")
        produce = list(PRODUCE_IMPORT_PCT)
        node_labels = ["Imported", "Domestic-grown"] + produce
        imp_idx, dom_idx = 0, 1
        src, tgt, val, lcolor = [], [], [], []
        for j, p in enumerate(produce):
            pidx = 2 + j
            imp = PRODUCE_IMPORT_PCT[p]
            src += [imp_idx, dom_idx]; tgt += [pidx, pidx]
            val += [imp, 100 - imp]
            lcolor += ["rgba(215,48,39,0.45)", "rgba(46,139,87,0.45)"]
        node_colors = ["#d73027", "#2e8b57", "#5aa5d8", "#e0679a"]
        fig = go.Figure(go.Sankey(
            node=dict(label=node_labels, color=node_colors, pad=18, thickness=16),
            link=dict(source=src, target=tgt, value=val, color=lcolor),
        ))
        fig.update_layout(height=380, margin={"l": 5, "r": 5, "t": 10, "b": 10})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Flow width = % of consumption. ~75% of fresh vegetables and the "
                   "bulk of fresh fruit are imported (produce shares approximate).")

    tooltip(
        "Why the opposite flows? (the comparative-advantage story)",
        "Canada's prairies and long-storing bulk crops make it a natural **grain "
        "exporter** — it grows far more than 40M people eat. But its cold, short "
        "season makes year-round **perishable produce** costly to grow, so it "
        "**imports** most fresh fruit & vegetables. For FarmRisk this is the punch "
        "line: Ontario's field crops sit on the **export** side, so their value is "
        "set by **global** prices — which is exactly why a climate shock to Ontario "
        "yield transmits into national export revenue, not just local income.",
    )
    sources_panel(["Canada agri-food trade / export & import dependence"])


def page_regional(units: pd.DataFrame, county_tbl: pd.DataFrame,
                  risk: Dict[str, dict], wheat_ts: pd.DataFrame) -> None:
    st.header("📍 Regional — the pilot counties")
    county = st.sidebar.selectbox("Select a county", units["county_name"].tolist())
    row = units[units["county_name"] == county].iloc[0]
    rb = risk.get(county, {})

    left, right = st.columns([1.3, 1.0])
    with left:
        st.subheader("Pilot counties")
        st.plotly_chart(_county_map(units, county), use_container_width=True)
    with right:
        st.subheader(f"{county} — key facts")
        a, b = st.columns(2)
        a.metric("Arable area", f"{row['arable_area_ha']/1000:,.0f}k ha")
        b.metric("Dominant crop", _dominant_crop(county_tbl, county))
        a.metric("Soil texture", row["soil_texture_class"])
        b.metric("Drainage", row["drainage_class"])
        a.metric("Plant-available water", f"{row['soil_awc_mm']:.0f} mm")
        b.metric("Soil organic carbon", f"{row['soil_organic_carbon_pct']:.1f}%")
        st.caption(f"Agro-ecozone: {row['agro_ecozone']} · elevation {row['elevation_m']:.0f} m")

    if rb:
        st.subheader("Risk KPIs (Phase-1 baseline, winter wheat)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Expected yield", f"{rb['expected_yield_t_ha']:.2f} t/ha")
        k2.metric("Yield volatility (CV)", f"{rb['cv_detrended_pct']:.1f}%",
                  help="Detrended coefficient of variation — climate-driven risk.")
        k3.metric("1-in-10 shortfall (VaR)", f"{rb['var_shortfall_pct']:.1f}%",
                  help="Expected yield loss in a 1-in-10 bad year.")
        k4.metric("Worst year", f"{rb['worst_year']} ({rb['worst_year_yield_t_ha']:.2f})")

    st.subheader(f"{county} — winter-wheat yield trend (OMAFRA, 2004–2024)")
    ts = wheat_ts[wheat_ts["county_name"] == county]
    if not ts.empty:
        fig = px.line(ts, x="crop_year", y="yield_t_ha", markers=True,
                      labels={"yield_t_ha": "Yield (t/ha)", "crop_year": ""})
        fig.update_traces(line_color="#8c6d1f")
        fig.update_layout(height=300, margin={"l": 10, "r": 10, "t": 10, "b": 10})
        st.plotly_chart(fig, use_container_width=True)
    st.caption("For side-by-side county comparison see the 🏆 County Performance page.")


def page_sector_guide() -> None:
    st.header("🎓 Sector Guide — why Ontario is an agricultural powerhouse")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "**1. Climate & soil.** The longest growing season in Canada, moderated "
            "by the Great Lakes, over deep fertile loams — ideal for corn, soybeans "
            "and winter wheat.\n\n"
            "**2. Supply-chain density.** Elevators, crushers, feed mills and food "
            "manufacturers sit beside the farms, so crops reach value fast and cheap."
        )
    with c2:
        st.markdown(
            "**3. Agri-processing & innovation.** Canada's largest food & beverage "
            "manufacturing base turns raw grain into higher-value products.\n\n"
            "**4. Greenhouse cluster.** The largest greenhouse-vegetable cluster in "
            "North America (~62% of Canadian area) claws back produce-import "
            "dependence."
        )
    tooltip(
        "Trade dynamics: 'export bulk, import perishables'",
        "Canada exports **>50%** of what it grows (canola ~90%, wheat ~75%, soy "
        "~65%) because bulk grain stores and ships well. It imports the perishable "
        "produce its climate can't supply cheaply (**~75% of fresh vegetables**). "
        "Ontario's field crops are on the export side — tied to global prices.",
    )
    sources_panel(["Ontario production & share of Canada (corn/soy/winter wheat, 2022)",
                   "Canada agri-food trade / export & import dependence"])


# --------------------------------------------------------------------------- #
# Regional helpers
# --------------------------------------------------------------------------- #

def _county_map(units: pd.DataFrame, selected: str) -> go.Figure:
    df = units.copy()
    df["selected"] = df["county_name"].eq(selected)
    fig = px.scatter_mapbox(
        df, lat="centroid_lat", lon="centroid_lon", size="arable_area_ha",
        color="selected", color_discrete_map={True: "#d73027", False: "#1b7837"},
        size_max=34, zoom=6.3, hover_name="county_name",
        hover_data={"soil_texture_class": True, "arable_area_ha": ":,.0f",
                    "selected": False, "centroid_lat": False, "centroid_lon": False},
    )
    fig.update_layout(mapbox_style="open-street-map",
                      mapbox_center={"lat": 43.1, "lon": -81.5},
                      margin={"r": 0, "t": 0, "l": 0, "b": 0}, height=430,
                      showlegend=False)
    return fig


def _dominant_crop(county_tbl: pd.DataFrame, county: str) -> str:
    sub = county_tbl[county_tbl["county_name"] == county]
    return sub.loc[sub["area_ha"].idxmax(), "crop"] if not sub.empty else "n/a"


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #

def main() -> None:
    st.set_page_config(page_title="Ontario & Canada Agri Intelligence Hub",
                       page_icon="🌾", layout="wide")
    db_path = str(_parse_db_arg())
    if not Path(db_path).exists():
        st.error(f"Database not found: {db_path}. Run the ingestion pipeline first.")
        st.stop()

    units = load_spatial_units(db_path)
    wheat = load_winter_wheat(db_path)
    wheat_ts = load_winter_wheat_timeseries(db_path)
    risk = load_risk_baseline(str(DEFAULT_RISK_JSON))
    county_tbl = county_crop_table(wheat)

    st.sidebar.title("🌾 Agri Intelligence Hub")
    st.sidebar.caption("Comparative view: performance & market flow")
    view = st.sidebar.radio(
        "View",
        ["🌍 Global Rank", "🇨🇦 National", "🏆 County Performance",
         "🔀 Trade Dynamics", "📍 Regional", "🎓 Sector Guide"],
    )
    st.sidebar.divider()

    st.title("Ontario & Canada — Agricultural Intelligence Hub")

    if view.startswith("🌍"):
        page_global_rank()
    elif view.startswith("🇨🇦"):
        page_national()
    elif view.startswith("🏆"):
        page_county_performance(county_tbl)
    elif view.startswith("🔀"):
        page_trade()
    elif view.startswith("📍"):
        page_regional(units, county_tbl, risk, wheat_ts)
    else:
        page_sector_guide()

    st.sidebar.info(
        "Live from database: soil traits, winter-wheat yields, risk KPIs.\n\n"
        "Reference statistics are curated public data — see each page's "
        "*Data sources* panel and `docs/agri_data_linkage.md`."
    )


if __name__ == "__main__":
    main()
