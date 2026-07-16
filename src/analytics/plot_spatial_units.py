"""
FarmRisk.AI — Analytics: Spatial-unit study-site map.

Reads the ``spatial_units`` table from ``data/farmrisk.db`` and renders the pilot
county centroids on a map of Ontario so the spatial distribution of the study
sites can be reviewed at a glance.

Boundary layer strategy (graceful degradation)
----------------------------------------------
The map prefers a real GIS boundary but never *requires* one, so it runs in an
offline / minimal environment:

  1. If ``geopandas`` is importable AND a provincial boundary file is available
     (``--boundary <path>`` or a bundled Natural Earth / StatCan layer), Ontario
     is drawn from that authoritative polygon.
  2. Otherwise the module falls back to a self-contained *schematic* Ontario
     outline (a coarse hand-digitised polygon, WGS84) plus labelled Great-Lakes
     reference text — enough to place the sites geographically without any
     download. The fallback is clearly annotated as schematic so it is never
     mistaken for a survey-grade boundary.

Either way the centroids themselves are exact (read straight from the database)
and are sized by arable area and labelled by county.

Output: a two-panel figure (province context + Southwestern-Ontario zoom) saved
as PNG.

CLI:
    python -m src.analytics.plot_spatial_units \
        --db data/farmrisk.db --out docs/figures/spatial_units_map.png
    # optional authoritative boundary (any geopandas-readable polygon of Ontario):
    python -m src.analytics.plot_spatial_units --boundary data/ontario.gpkg
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless / file-only backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"
DEFAULT_OUT_PATH = REPO_ROOT / "docs" / "figures" / "spatial_units_map.png"

LOGGER = logging.getLogger("farmrisk.analytics.map")

# Palette (colour-blind-friendly).
SITE_COLORS = ("#1b7837", "#762a83", "#2166ac", "#b35806", "#01665e", "#c51b7d")
LAND_FILL = "#eef3ec"
LAND_EDGE = "#5a6b57"
WATER = "#dCEAF3"

# --------------------------------------------------------------------------- #
# Schematic Ontario outline (WGS84 lon/lat) — coarse fallback context only.
# Digitised by hand at low resolution; recognisable but NOT survey-grade.
# --------------------------------------------------------------------------- #
ONTARIO_OUTLINE: Tuple[Tuple[float, float], ...] = (
    (-95.15, 49.00),   # SW corner (Lake of the Woods / Manitoba)
    (-95.15, 51.50),
    (-94.80, 53.00),
    (-93.30, 54.20),
    (-91.00, 55.10),
    (-88.90, 56.85),   # Hudson Bay coast (northernmost)
    (-87.00, 55.90),
    (-85.50, 55.30),
    (-84.00, 54.60),
    (-82.30, 55.20),   # James Bay (NE)
    (-79.55, 51.50),   # James Bay (SE) / Quebec border
    (-79.52, 48.40),   # Quebec border south
    (-79.00, 47.50),
    (-77.60, 46.30),   # Ottawa River bend
    (-74.75, 45.60),
    (-74.35, 45.00),   # SE tip (near Cornwall)
    (-76.50, 44.20),   # Lake Ontario NE (Kingston)
    (-79.00, 43.25),   # Niagara
    (-79.80, 42.90),   # Lake Erie north shore
    (-82.50, 41.90),   # Point Pelee / Windsor (southernmost)
    (-82.55, 42.55),   # Lake St. Clair
    (-82.40, 43.10),   # Sarnia (Lake Huron south)
    (-81.70, 44.50),   # Lake Huron east coast
    (-81.60, 45.25),   # Bruce Peninsula tip
    (-84.35, 46.50),   # Sault Ste. Marie
    (-88.30, 48.40),   # Thunder Bay (Lake Superior)
    (-89.90, 48.10),
    (-93.80, 48.55),   # Rainy River
    (-95.15, 49.00),   # close
)

# Great-Lakes reference labels for the zoom panel (approx. lon, lat, name).
LAKE_LABELS: Tuple[Tuple[float, float, str], ...] = (
    (-82.10, 44.35, "Lake\nHuron"),
    (-82.75, 42.30, "Lake\nSt. Clair"),
    (-81.40, 42.25, "Lake Erie"),
)


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #

def read_spatial_units(db_path: Path) -> pd.DataFrame:
    """Read the study-site centroids and traits from spatial_units."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found: {db_path}. Run database_initializer.py first."
        )
    with sqlite3.connect(str(db_path)) as conn:
        df = pd.read_sql(
            "SELECT unit_id, unit_code, county_name, centroid_lat, centroid_lon, "
            "soil_texture_class, arable_area_ha, agro_ecozone "
            "FROM spatial_units ORDER BY unit_id",
            conn,
        )
    if df.empty:
        raise RuntimeError("spatial_units is empty; run database_initializer.py first.")
    LOGGER.info("Read %d spatial units from %s.", len(df), db_path)
    return df


# --------------------------------------------------------------------------- #
# Boundary resolution (authoritative if possible, schematic otherwise)
# --------------------------------------------------------------------------- #

def load_boundary(boundary_path: Optional[Path]):
    """Return (kind, geometry) for the province boundary.

    kind == 'geopandas' -> geometry is a GeoDataFrame of Ontario.
    kind == 'schematic' -> geometry is the fallback (lon, lat) outline array.
    """
    if boundary_path is not None:
        try:
            import geopandas as gpd  # noqa: WPS433 (optional dependency)
            gdf = gpd.read_file(str(boundary_path)).to_crs(epsg=4326)
            # If the layer is national/multi-province, try to isolate Ontario.
            for col in ("PRENAME", "name", "NAME", "prov_name_en", "province"):
                if col in gdf.columns:
                    match = gdf[gdf[col].astype(str).str.contains("Ontario", case=False)]
                    if not match.empty:
                        gdf = match
                        break
            LOGGER.info("Loaded authoritative boundary from %s (%d feature(s)).",
                        boundary_path, len(gdf))
            return "geopandas", gdf
        except ImportError:
            LOGGER.warning("geopandas not available; using schematic Ontario outline.")
        except Exception as exc:  # unreadable file, bad CRS, etc.
            LOGGER.warning("Could not read boundary '%s' (%s); using schematic outline.",
                           boundary_path, exc)
    else:
        LOGGER.info("No --boundary supplied; using self-contained schematic outline.")
    return "schematic", np.asarray(ONTARIO_OUTLINE, dtype=float)


def _draw_boundary(ax, kind: str, geom) -> None:
    """Draw the province polygon onto ``ax`` for whichever boundary kind we have."""
    if kind == "geopandas":
        geom.plot(ax=ax, facecolor=LAND_FILL, edgecolor=LAND_EDGE, linewidth=1.0, zorder=1)
    else:
        ax.fill(geom[:, 0], geom[:, 1], facecolor=LAND_FILL, edgecolor=LAND_EDGE,
                linewidth=1.0, zorder=1)


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #

def _marker_sizes(area_ha: np.ndarray) -> np.ndarray:
    """Scale marker area by arable hectares (perceptually reasonable range)."""
    a = area_ha.astype(float)
    lo, hi = a.min(), a.max()
    norm = (a - lo) / (hi - lo) if hi > lo else np.full_like(a, 0.5)
    return 160.0 + norm * 520.0


def build_map(
    df: pd.DataFrame,
    kind: str,
    geom,
    out_path: Path,
) -> Path:
    """Render the two-panel study-site map and write it to ``out_path``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    colors = [SITE_COLORS[i % len(SITE_COLORS)] for i in range(len(df))]
    sizes = _marker_sizes(df["arable_area_ha"].to_numpy())
    lons = df["centroid_lon"].to_numpy(float)
    lats = df["centroid_lat"].to_numpy(float)

    # Zoom window around the study cluster (with padding).
    pad = 0.9
    zx = (lons.min() - pad, lons.max() + pad)
    zy = (lats.min() - pad, lats.max() + pad)

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(15, 8.5), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # ---- Panel 0: whole-province context -------------------------------- #
    ax0.set_facecolor(WATER)
    _draw_boundary(ax0, kind, geom)
    ax0.scatter(lons, lats, s=sizes * 0.5, c=colors, edgecolor="black",
                linewidth=0.7, zorder=5)
    # Highlight the zoom extent on the context map.
    ax0.add_patch(Rectangle(
        (zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0],
        fill=False, edgecolor="#d73027", linewidth=1.8, linestyle="--", zorder=6,
    ))
    ax0.annotate("Study region\n(SW Ontario)", xy=(zx[1], zy[1]),
                 xytext=(zx[1] + 1.5, zy[1] + 2.5), color="#d73027", fontsize=10,
                 fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#d73027", lw=1.4))
    ax0.set_xlim(-96.0, -73.5)
    ax0.set_ylim(41.0, 57.5)
    ax0.set_title("Ontario — pilot study sites (province context)", fontsize=12,
                  fontweight="bold")
    ax0.set_xlabel("Longitude (°)")
    ax0.set_ylabel("Latitude (°)")
    ax0.grid(True, linestyle=":", alpha=0.4)
    _fix_aspect(ax0)

    # ---- Panel 1: Southwestern-Ontario zoom ----------------------------- #
    ax1.set_facecolor(WATER)
    _draw_boundary(ax1, kind, geom)
    ax1.scatter(lons, lats, s=sizes, c=colors, edgecolor="black", linewidth=0.9,
                zorder=5)
    for _, r in df.iterrows():
        ax1.annotate(
            f"{r['county_name']} ({r['unit_code']})\n"
            f"{r['arable_area_ha']/1000:.0f}k ha · {r['soil_texture_class']}",
            xy=(r["centroid_lon"], r["centroid_lat"]),
            xytext=(6, 6), textcoords="offset points", fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.5", alpha=0.85),
            zorder=7,
        )
    for lon, lat, name in LAKE_LABELS:
        if zx[0] <= lon <= zx[1] and zy[0] <= lat <= zy[1]:
            ax1.text(lon, lat, name, fontsize=9, style="italic", color="#2166ac",
                     ha="center", va="center", zorder=4)
    ax1.set_xlim(*zx)
    ax1.set_ylim(*zy)
    ax1.set_title("Southwestern Ontario — winter-wheat pilot counties (zoom)",
                  fontsize=12, fontweight="bold")
    ax1.set_xlabel("Longitude (°)")
    ax1.set_ylabel("Latitude (°)")
    ax1.grid(True, linestyle=":", alpha=0.4)
    _fix_aspect(ax1)

    boundary_note = (
        "Boundary: authoritative GIS layer"
        if kind == "geopandas"
        else "Boundary: schematic outline (coarse, WGS84) — for context only"
    )
    fig.suptitle("FarmRisk.AI — spatial_units study-site distribution",
                 fontsize=15, fontweight="bold", y=0.98)
    fig.text(0.5, 0.015,
             f"Centroids read from spatial_units (exact). {boundary_note}. "
             f"Marker size ∝ arable area. CRS: EPSG:4326.",
             ha="center", fontsize=9, color="0.35")

    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Wrote map: %s", out_path)
    return out_path


def _fix_aspect(ax) -> None:
    """Set a latitude-corrected aspect so distances aren't visually distorted."""
    ymid = np.mean(ax.get_ylim())
    ax.set_aspect(1.0 / np.cos(np.radians(ymid)))


# --------------------------------------------------------------------------- #
# Orchestration & CLI
# --------------------------------------------------------------------------- #

def run(db_path: Path, out_path: Path, boundary_path: Optional[Path]) -> Path:
    df = read_spatial_units(db_path)
    kind, geom = load_boundary(boundary_path)
    return build_map(df, kind, geom, out_path)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plot spatial_units study-site centroids on a map of Ontario."
    )
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH,
                   help=f"SQLite database path (default: {DEFAULT_DB_PATH}).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH,
                   help=f"Output PNG path (default: {DEFAULT_OUT_PATH}).")
    p.add_argument("--boundary", type=Path, default=None,
                   help="Optional geopandas-readable Ontario boundary polygon.")
    p.add_argument("--quiet", action="store_true", help="Suppress INFO logs.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        out = run(args.db, args.out, args.boundary)
    except (FileNotFoundError, RuntimeError) as exc:
        LOGGER.error("Map generation aborted: %s", exc)
        return 1
    print(f"\nFarmRisk.AI — study-site map written to: {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
