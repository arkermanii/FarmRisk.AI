"""
FarmRisk.AI — Analytics: Interactive Panel Visualizer / Validation Dashboard.

Builds a browser-based Plotly dashboard that maps and validates the winter-wheat
panel for Southwestern Ontario. It joins the database panel (yields + climate
indices) to streamed public county-boundary polygons and renders:

  * a county choropleth focused on SW Ontario;
  * an animation slider over ``crop_year`` (2004–2024);
  * a dropdown toggling the colour metric between flowering heat-stress days
    (> 30 °C) and yield (t/ha);
  * the exact ``spatial_units`` centroids overlaid as scatter points, so the
    geometry merge can be eyeballed against the database anchors.

Provenance contract (enforced in SQL):
  --source REAL  ->  historical_yields.data_source = 'OMAFRA'
                     climate_indices_historical.data_source = 'ERA5-Land'
  --source MOCK  ->  historical_yields.data_source = 'MOCK'
                     climate_indices_historical.data_source = 'MOCK'

Dependencies are imported lazily so the database/contract logic stays importable
and testable with only pandas + the standard library. ``plotly`` is required to
render; ``geopandas`` is optional (a pandas/json streaming path is the default,
with a centroid-square fallback if the remote boundaries are unreachable).

CLI:
    python -m src.analytics.visualizer --source REAL
    python -m src.analytics.visualizer --source MOCK --output dash.html --no-browser
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import webbrowser
from difflib import get_close_matches
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.request import Request, urlopen

import pandas as pd

# --------------------------------------------------------------------------- #
# Paths, constants & logging
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"
DEFAULT_OUTPUT_HTML = DATA_DIR / "farmrisk_dashboard.html"

LOGGER = logging.getLogger("farmrisk.analytics.visualizer")

PANEL_START_YEAR = 2004
PANEL_END_YEAR = 2024

# Public national Census-Division boundary GeoJSON (raw GitHub asset). Override
# with --boundary-url. The loader is schema-tolerant about the name property.
DEFAULT_BOUNDARY_URL = (
    "https://raw.githubusercontent.com/jpmckinney/open_data_canada/"
    "master/maps/census-divisions-areas.geojson"
)

# Provenance tags per --source choice: (yield_source, climate_source).
SOURCE_CONTRACT: Dict[str, Tuple[str, str]] = {
    "REAL": ("OMAFRA", "ERA5-Land"),
    "MOCK": ("MOCK", "MOCK"),
}

# The two switchable colour metrics: column -> (label, colorscale).
METRICS: Dict[str, Tuple[str, str]] = {
    "heat_stress_days_gt30": ("Heat Stress Days (>30°C)", "OrRd"),
    "yield_t_ha": ("Yield (t/ha)", "YlGn"),
}

# SW-Ontario map framing.
MAP_CENTER = {"lat": 43.3, "lon": -81.3}
MAP_ZOOM = 6.2
MAPBOX_STYLE = "carto-positron"  # token-free raster style

# Candidate property keys that may hold the county / CD name in the GeoJSON.
NAME_PROPERTY_CANDIDATES: Tuple[str, ...] = (
    "CDNAME", "CDNAME_EN", "cd_name", "cdname", "PRENAME", "NAME", "name",
    "county", "county_name", "ENGLISH_NA", "GEONAME",
)


# --------------------------------------------------------------------------- #
# County-name normalisation (shared contract with the ingestion layer)
# --------------------------------------------------------------------------- #

def normalize_county_name(raw: object) -> str:
    """Canonicalise any county spelling to a lowercase hyphenated key.

    Handles "Huron County", "Huron", the Chatham-Kent municipality wrapper, and
    en-dash vs hyphen, so database names and external boundary names align.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = str(raw).strip().lower().replace("–", "-").replace("—", "-")
    s = re.sub(r"\b(the\s+)?(county|municipality|district|division)\s+of\s+", "", s)
    s = re.sub(r"\s+(county|municipality|district|cd)\b", "", s)
    s = re.sub(r"[\s_]+", " ", s).strip()
    if s in ("chatham kent", "chatham-kent"):
        return "chatham-kent"
    return s.replace(" ", "-")


# --------------------------------------------------------------------------- #
# 1. Data ingestion & contract compliance
# --------------------------------------------------------------------------- #

def load_panel(db_path: Path, source: str) -> pd.DataFrame:
    """Load the contract-compliant county-year panel for the chosen source.

    Joins spatial_units → historical_yields → climate_indices_historical with
    provenance filters bound as parameters (never string-formatted), so REAL and
    MOCK views can never bleed into one another. Returns one row per county-year
    with the centroid, yield and heat-stress columns the dashboard needs.
    """
    source = source.upper()
    if source not in SOURCE_CONTRACT:
        raise ValueError(f"--source must be one of {list(SOURCE_CONTRACT)}; got {source!r}")
    yield_src, climate_src = SOURCE_CONTRACT[source]

    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}. Build it first.")

    sql = """
        SELECT s.unit_id,
               s.county_name,
               s.unit_code,
               s.centroid_lat,
               s.centroid_lon,
               y.crop_year,
               y.yield_t_ha,
               c.heat_stress_days_gt30,
               c.gdd_base0_c
        FROM   spatial_units s
        JOIN   historical_yields y
               ON y.unit_id = s.unit_id AND y.data_source = ?
        JOIN   climate_indices_historical c
               ON c.unit_id = s.unit_id
              AND c.crop_year = y.crop_year
              AND c.data_source = ?
        WHERE  y.crop_year BETWEEN ? AND ?
        ORDER  BY y.crop_year, s.unit_id
    """
    with sqlite3.connect(str(db_path)) as conn:
        df = pd.read_sql(
            sql, conn,
            params=(yield_src, climate_src, PANEL_START_YEAR, PANEL_END_YEAR),
        )

    if df.empty:
        raise RuntimeError(
            f"No rows for source={source} (yields='{yield_src}', climate='{climate_src}'). "
            "Has the corresponding loader been run?"
        )
    df["county_key"] = df["county_name"].map(normalize_county_name)
    LOGGER.info("Loaded %d %s panel rows across %d counties, years %d–%d.",
                len(df), source, df["county_key"].nunique(),
                int(df["crop_year"].min()), int(df["crop_year"].max()))
    return df


# --------------------------------------------------------------------------- #
# 2. Geospatial boundary alignment
# --------------------------------------------------------------------------- #

def _stream_geojson(url: str, timeout: int = 30) -> dict:
    """Stream a GeoJSON FeatureCollection from a URL into a dict."""
    LOGGER.info("Streaming county boundaries: %s", url)
    req = Request(url, headers={"User-Agent": "FarmRisk.AI/visualizer"})
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310 (trusted, configurable)
        data = json.loads(resp.read().decode("utf-8"))
    feats = data.get("features", [])
    if not feats:
        raise ValueError("Streamed GeoJSON contained no features.")
    LOGGER.info("Streamed %d boundary features.", len(feats))
    return data


def _resolve_name_property(feature: dict) -> str:
    """Find which property key holds the CD/county name."""
    props = feature.get("properties", {})
    lowered = {k.lower(): k for k in props}
    for cand in NAME_PROPERTY_CANDIDATES:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    raise KeyError(
        f"No county-name property found. Available keys: {list(props)}. "
        "Extend NAME_PROPERTY_CANDIDATES."
    )


def align_boundaries(
    county_keys: List[str],
    url: str = DEFAULT_BOUNDARY_URL,
    centroids: Optional[pd.DataFrame] = None,
    fuzzy_cutoff: float = 0.82,
) -> dict:
    """Return a GeoJSON of just our counties, each tagged with ``county_id``.

    Streams the public boundary file, normalises each feature's name, and matches
    it to our database counties by exact key first, then a conservative fuzzy
    fallback (``difflib``). Every kept feature gets a ``county_id`` property equal
    to the canonical county key, which the choropleth uses as its location id.

    If streaming fails (offline, blocked, schema surprise), falls back to drawing
    a small square around each database centroid so the dashboard still renders
    and the centroid overlay remains meaningful.
    """
    target = set(county_keys)
    try:
        raw = _stream_geojson(url)
        name_prop = _resolve_name_property(raw["features"][0])

        # Build a lookup of normalised feature names for fuzzy matching.
        feat_keys = [normalize_county_name(f["properties"].get(name_prop)) for f in raw["features"]]
        key_to_feat = dict(zip(feat_keys, raw["features"]))

        kept: List[dict] = []
        for ckey in target:
            match = ckey if ckey in key_to_feat else None
            if match is None:
                close = get_close_matches(ckey, feat_keys, n=1, cutoff=fuzzy_cutoff)
                match = close[0] if close else None
            if match is None:
                LOGGER.warning("No boundary polygon matched county '%s'.", ckey)
                continue
            feat = json.loads(json.dumps(key_to_feat[match]))  # deep copy
            feat["properties"] = {"county_id": ckey,
                                  "source_name": key_to_feat[match]["properties"].get(name_prop)}
            kept.append(feat)

        if not kept:
            raise RuntimeError("No boundary features matched our counties.")
        LOGGER.info("Aligned %d/%d counties to boundary polygons.", len(kept), len(target))
        return {"type": "FeatureCollection", "features": kept}

    except Exception as exc:  # noqa: BLE001 - any failure -> graceful fallback
        LOGGER.warning("Boundary streaming/alignment failed (%s); using centroid squares.", exc)
        if centroids is None:
            raise
        return _centroid_square_geojson(centroids)


def _centroid_square_geojson(centroids: pd.DataFrame, half_deg: float = 0.22) -> dict:
    """Offline fallback: a small square polygon around each database centroid."""
    feats = []
    for row in centroids.itertuples(index=False):
        lat, lon = float(row.centroid_lat), float(row.centroid_lon)
        ring = [
            [lon - half_deg, lat - half_deg],
            [lon + half_deg, lat - half_deg],
            [lon + half_deg, lat + half_deg],
            [lon - half_deg, lat + half_deg],
            [lon - half_deg, lat - half_deg],
        ]
        feats.append({
            "type": "Feature",
            "properties": {"county_id": normalize_county_name(row.county_name)},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        })
    LOGGER.info("Built %d centroid-square fallback polygons.", len(feats))
    return {"type": "FeatureCollection", "features": feats}


# --------------------------------------------------------------------------- #
# 3. Interactive dashboard build
# --------------------------------------------------------------------------- #

def build_dashboard(panel: pd.DataFrame, geojson: dict, source: str):
    """Assemble the animated, metric-toggling choropleth + centroid overlay.

    Implementation note: two choropleth traces are stacked (one per metric); the
    animation frames update *both* traces' z for each year, while the metric
    dropdown toggles which trace is visible. This keeps the year slider and the
    metric switch independent and lets each metric keep its own colour scale and
    a fixed value range for cross-year comparability.
    """
    import plotly.graph_objects as go  # lazy: only needed to render

    # Locations are the county ids present in the aligned geojson.
    locations = [f["properties"]["county_id"] for f in geojson["features"]]
    years = sorted(panel["crop_year"].unique())

    # Per-(county, year) value lookups for each metric.
    def _lookup(col: str) -> Dict[Tuple[str, int], float]:
        return {
            (r.county_key, int(r.crop_year)): getattr(r, col)
            for r in panel.itertuples(index=False)
        }

    metric_cols = list(METRICS)  # ['heat_stress_days_gt30', 'yield_t_ha']
    lookups = {col: _lookup(col) for col in metric_cols}

    def _z(col: str, year: int) -> List[Optional[float]]:
        lk = lookups[col]
        return [lk.get((cid, year)) for cid in locations]

    # Fixed colour ranges across all years for stable, comparable animation.
    ranges = {col: (float(panel[col].min()), float(panel[col].max())) for col in metric_cols}

    # Two choropleth traces: heat (visible) and yield (hidden), + centroid overlay.
    def _choropleth(col: str, visible: bool) -> "go.Choroplethmapbox":
        label, scale = METRICS[col]
        zmin, zmax = ranges[col]
        return go.Choroplethmapbox(
            geojson=geojson,
            locations=locations,
            z=_z(col, years[0]),
            featureidkey="properties.county_id",
            colorscale=scale,
            zmin=zmin, zmax=zmax,
            marker_opacity=0.78,
            marker_line_width=0.6,
            colorbar_title=label,
            name=label,
            visible=visible,
            hovertemplate="<b>%{location}</b><br>" + label + ": %{z}<extra></extra>",
        )

    centroids = panel.drop_duplicates("county_key")
    scatter = go.Scattermapbox(
        lat=centroids["centroid_lat"], lon=centroids["centroid_lon"],
        mode="markers+text",
        marker=dict(size=10, color="#111111"),
        text=centroids["county_name"], textposition="top right",
        textfont=dict(size=11, color="#111111"),
        name="DB centroids", hoverinfo="text", showlegend=True,
    )

    fig = go.Figure(
        data=[_choropleth("heat_stress_days_gt30", True),
              _choropleth("yield_t_ha", False),
              scatter]
    )

    # Animation frames: update z of BOTH choropleth traces (indices 0 and 1).
    frames = []
    for yr in years:
        frames.append(go.Frame(
            name=str(yr),
            data=[go.Choroplethmapbox(z=_z("heat_stress_days_gt30", yr)),
                  go.Choroplethmapbox(z=_z("yield_t_ha", yr))],
            traces=[0, 1],
        ))
    fig.frames = frames

    # Year slider.
    slider = {
        "active": 0,
        "currentvalue": {"prefix": "Crop year: ", "font": {"size": 14}},
        "pad": {"t": 40},
        "steps": [
            {"label": str(yr), "method": "animate",
             "args": [[str(yr)],
                      {"mode": "immediate",
                       "frame": {"duration": 0, "redraw": True},
                       "transition": {"duration": 0}}]}
            for yr in years
        ],
    }

    # Play/pause + metric dropdown.
    play_pause = {
        "type": "buttons", "direction": "left", "showactive": False,
        "x": 0.0, "y": 0, "xanchor": "left", "yanchor": "top", "pad": {"t": 40, "r": 10},
        "buttons": [
            {"label": "▶ Play", "method": "animate",
             "args": [None, {"fromcurrent": True,
                             "frame": {"duration": 700, "redraw": True},
                             "transition": {"duration": 200}}]},
            {"label": "❚❚ Pause", "method": "animate",
             "args": [[None], {"mode": "immediate",
                               "frame": {"duration": 0, "redraw": False}}]},
        ],
    }
    metric_dropdown = {
        "type": "dropdown", "direction": "down", "showactive": True,
        "x": 1.0, "y": 1.08, "xanchor": "right", "yanchor": "top",
        "buttons": [
            {"label": "Heat Stress Days (>30°C)", "method": "restyle",
             "args": [{"visible": [True, False, True]}]},
            {"label": "Yield (t/ha)", "method": "restyle",
             "args": [{"visible": [False, True, True]}]},
        ],
    }

    fig.update_layout(
        title=f"FarmRisk.AI — SW Ontario Winter-Wheat Panel ({source} data)",
        mapbox=dict(style=MAPBOX_STYLE, center=MAP_CENTER, zoom=MAP_ZOOM),
        margin=dict(l=0, r=0, t=70, b=0),
        sliders=[slider],
        updatemenus=[play_pause, metric_dropdown],
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01,
                    bgcolor="rgba(255,255,255,0.7)"),
    )
    return fig


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run(
    db_path: Path,
    source: str,
    boundary_url: str = DEFAULT_BOUNDARY_URL,
    output_html: Path = DEFAULT_OUTPUT_HTML,
    open_browser: bool = True,
) -> Path:
    """Build the dashboard, write it to HTML, and (optionally) open a browser."""
    panel = load_panel(db_path, source)
    centroids = panel.drop_duplicates("county_key")[
        ["county_name", "centroid_lat", "centroid_lon"]
    ]
    geojson = align_boundaries(sorted(panel["county_key"].unique()), boundary_url, centroids)
    fig = build_dashboard(panel, geojson, source.upper())

    output_html = Path(output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_html), auto_open=False, include_plotlyjs="cdn")
    LOGGER.info("Dashboard written to %s", output_html)
    if open_browser:
        webbrowser.open_new_tab(output_html.resolve().as_uri())
    return output_html


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Interactive FarmRisk.AI panel map (Plotly choropleth)."
    )
    p.add_argument("--source", choices=["REAL", "MOCK"], default="REAL",
                   help="Provenance view: REAL (OMAFRA+ERA5-Land) or MOCK.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH,
                   help=f"SQLite database path (default: {DEFAULT_DB_PATH}).")
    p.add_argument("--boundary-url", default=DEFAULT_BOUNDARY_URL,
                   help="Public county-boundary GeoJSON URL.")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_HTML,
                   help=f"Output HTML path (default: {DEFAULT_OUTPUT_HTML}).")
    p.add_argument("--no-browser", action="store_true",
                   help="Write the HTML but do not open a browser tab.")
    p.add_argument("--quiet", action="store_true", help="Suppress INFO logs.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        path = run(
            db_path=args.db, source=args.source, boundary_url=args.boundary_url,
            output_html=args.output, open_browser=not args.no_browser,
        )
    except (FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
        LOGGER.error("Dashboard build aborted: %s", exc)
        return 1
    print(f"\nDashboard ready: {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
