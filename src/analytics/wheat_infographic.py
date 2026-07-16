"""
FarmRisk.AI — Analytics: Winter-Wheat Overview Infographic.

Generates a high-fidelity, print-ready agricultural infographic (PNG + vector SVG):

  * Left   — GIS-style choropleth of *yield efficiency* (t/ha), diverging RdBu
             (red < 3.5, blue > 6.5) with a legend below.
  * Center — larger choropleth of *total production* (tonnes), sequential YlOrRd,
             with a quintile legend box and labelled cities (Windsor, London,
             Toronto, Ottawa).
  * Right  — horizontal benchmark bar chart of top producing counties with a
             dashed 'Ontario Provincial Average' reference line.

Style: clean corporate, minimalist sans-serif, white background with subtle grey
section borders, FarmRisk.AI wordmark, and an OMAFRA/StatCan source footer. Maps
are rendered as flat filled polygons with crisp boundaries (no blur / no artistic
effects), so high- and low-production areas separate clearly.

Data provenance
---------------
Pilot counties (Huron, Chatham-Kent, Perth) carry LIVE OMAFRA winter-wheat yield
and production from ``data/farmrisk.db``. Remaining Ontario counties use
representative OMAFRA-scale estimates so the province-wide choropleth reads
correctly (flagged in the footer). County geometry is a clean stylised tiling of
Southern/Eastern Ontario — recognisable and legible rather than survey-accurate.

CLI:
    python -m src.analytics.wheat_infographic --db data/farmrisk.db \
        --out docs/figures/winter_wheat_overview.png
"""

from __future__ import annotations

import argparse
import logging
import math
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Inter", "Roboto", "DejaVu Sans", "Arial"]

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"
DEFAULT_OUT = REPO_ROOT / "docs" / "figures" / "winter_wheat_overview.png"

LOGGER = logging.getLogger("farmrisk.analytics.infographic")

# --- Palette ---------------------------------------------------------------- #
INK = "#1f2933"
SUBINK = "#5a6b7b"
BORDER = "#d9dee3"
WATER = "#e8f1f7"
LAND = "#e9edf0"
ACCENT = "#0b6e4f"

RDBU = ["#67001f", "#b2182b", "#d6604d", "#f4a582", "#fddbc7", "#f7f7f7",
        "#d1e5f0", "#92c5de", "#4393c3", "#2166ac", "#053061"]
RDBU_CMAP = LinearSegmentedColormap.from_list("rdbu_yield", RDBU)
YIELD_MIN, YIELD_MAX = 3.5, 6.5

YLORRD = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]
QUINTILE_EDGES = [10_000, 50_000, 100_000, 200_000]
QUINTILE_LABELS = ["< 10,000 MT", "10,000 – 50,000 MT", "50,000 – 100,000 MT",
                   "100,000 – 200,000 MT", "> 200,000 MT"]

BAR_DARK, BAR_LIGHT = (8, 48, 107), (158, 202, 225)

# (row, col): (name, yield_t_ha, production_t, pilot?). col 0 = west, row 0 = north.
COUNTY_CELLS: Dict[Tuple[int, int], Tuple[str, float, float, bool]] = {
    (0, 0): ("Bruce", 5.6, 110_000, False),
    (0, 1): ("Grey", 5.2, 60_000, False),
    (0, 2): ("Simcoe", 5.0, 55_000, False),
    (0, 3): ("Kawartha", 4.6, 28_000, False),
    (0, 4): ("Renfrew", 4.1, 18_000, False),
    (1, 0): ("Huron", 6.67, 288_639, True),
    (1, 1): ("Wellington", 5.9, 120_000, False),
    (1, 2): ("Dufferin", 5.1, 40_000, False),
    (1, 3): ("Durham", 4.9, 33_000, False),
    (1, 4): ("Ottawa (East)", 4.3, 32_000, False),
    (2, 0): ("Lambton", 6.1, 150_000, False),
    (2, 1): ("Perth", 6.76, 180_348, True),
    (2, 2): ("Waterloo", 5.8, 72_000, False),
    (2, 3): ("Peel/Halton", 5.0, 22_000, False),
    (2, 4): ("Northumb.", 4.7, 35_000, False),
    (3, 0): ("Middlesex", 6.0, 165_000, False),
    (3, 1): ("Oxford", 6.2, 130_000, False),
    (3, 2): ("Brant", 5.7, 45_000, False),
    (3, 3): ("Hamilton", 5.2, 28_000, False),
    (3, 4): ("Pr. Edward", 4.8, 30_000, False),
    (4, 0): ("Essex", 5.9, 70_000, False),
    (4, 1): ("Chatham-Kent", 6.46, 226_218, True),
    (4, 2): ("Elgin", 5.8, 90_000, False),
    (4, 3): ("Norfolk", 5.5, 42_000, False),
    (4, 4): ("Niagara", 5.3, 38_000, False),
}
ROWS, COLS = 5, 5
GEO_W, GEO_H = 1000.0, 820.0

CITY_ANCHORS: Dict[str, Tuple[Tuple[int, int], Tuple[float, float]]] = {
    "Windsor": ((4, 0), (-30, 55)),
    "London": ((3, 0), (0, 0)),
    "Toronto": ((2, 3), (15, 70)),
    "Ottawa": ((1, 4), (25, -10)),
}
LAKES = [("LAKE HURON", 20, 430, 90), ("GEORGIAN BAY", 250, 20, 0),
         ("LAKE ERIE", 470, 805, 0), ("LAKE ONTARIO", 900, 700, 0)]


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def _lattice() -> List[List[Tuple[float, float]]]:
    nodes: List[List[Tuple[float, float]]] = []
    for j in range(ROWS + 1):
        row = []
        for i in range(COLS + 1):
            x = 95 + i * 162 + (j - ROWS / 2) * -7
            y = 70 + j * 138 + (i - COLS / 2) * 4
            x += 7 * math.sin(i * 1.7 + j * 0.9)
            y += 7 * math.cos(i * 1.1 + j * 1.3)
            row.append((x, y))
        nodes.append(row)
    return nodes


def _cell_polygon(nodes, j, i):
    return [nodes[j][i], nodes[j][i + 1], nodes[j + 1][i + 1], nodes[j + 1][i]]


def _centroid(pts):
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


# --------------------------------------------------------------------------- #
# Colour helpers
# --------------------------------------------------------------------------- #

def yield_color(value: float) -> str:
    norm = (min(max(value, YIELD_MIN), YIELD_MAX) - YIELD_MIN) / (YIELD_MAX - YIELD_MIN)
    return matplotlib.colors.to_hex(RDBU_CMAP(norm))


def production_color(value: float) -> str:
    for edge, color in zip(QUINTILE_EDGES, YLORRD):
        if value < edge:
            return color
    return YLORRD[-1]


def _bar_color(frac: float) -> Tuple[float, float, float]:
    return tuple((BAR_DARK[k] + (BAR_LIGHT[k] - BAR_DARK[k]) * frac) / 255 for k in range(3))


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #

def load_pilot_overrides(db_path: Path) -> Dict[str, Tuple[float, float]]:
    db_path = Path(db_path)
    if not db_path.exists():
        LOGGER.warning("DB not found (%s); using embedded pilot figures.", db_path)
        return {}
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT s.county_name, AVG(h.yield_t_ha), AVG(h.production_t) "
            "FROM historical_yields h JOIN spatial_units s ON s.unit_id = h.unit_id "
            "WHERE h.data_source = 'OMAFRA' AND h.crop_year >= 2020 GROUP BY s.unit_id"
        ).fetchall()
    return {name: (float(y), float(p)) for name, y, p in rows}


def _assemble_counties(db_path: Path) -> Dict[Tuple[int, int], dict]:
    overrides = load_pilot_overrides(db_path)
    counties: Dict[Tuple[int, int], dict] = {}
    for cell, (name, y, p, pilot) in COUNTY_CELLS.items():
        if pilot and name in overrides:
            y, p = overrides[name]
        counties[cell] = {"name": name, "yield": y, "prod": p, "pilot": pilot}
    return counties


# --------------------------------------------------------------------------- #
# Map rendering
# --------------------------------------------------------------------------- #

def _draw_map(ax, nodes, counties, mode: str, show_cities: bool) -> None:
    ax.set_xlim(0, GEO_W)
    ax.set_ylim(GEO_H, 0)          # invert y: geo y increases downward
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), GEO_W, GEO_H, facecolor=WATER, edgecolor="none",
                           zorder=0))

    # Land base then coloured counties (so any seam reads as land, not water).
    for (j, i) in counties:
        pts = _cell_polygon(nodes, j, i)
        ax.add_patch(Polygon(pts, closed=True, facecolor=LAND, edgecolor=LAND,
                             linewidth=2.5, zorder=1))
    for (j, i), c in counties.items():
        pts = _cell_polygon(nodes, j, i)
        fill = yield_color(c["yield"]) if mode == "yield" else production_color(c["prod"])
        edge = "#2b2f33" if c["pilot"] else "#ffffff"
        lw = 2.2 if c["pilot"] else 1.0
        ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge,
                             linewidth=lw, zorder=2))
        cx, cy = _centroid(pts)
        ax.text(cx, cy - 6, c["name"], ha="center", va="center",
                fontsize=6.6, fontweight="bold" if c["pilot"] else "medium",
                color="#1a2731", zorder=4)
        val = f'{c["yield"]:.1f}' if mode == "yield" else f'{c["prod"]/1000:.0f}k'
        ax.text(cx, cy + 8, val, ha="center", va="center", fontsize=6.4,
                color="#243642", zorder=4)
        if c["pilot"]:
            ax.text(cx, cy + 20, "PILOT", ha="center", va="center", fontsize=5,
                    color=ACCENT, fontweight="bold", zorder=4)

    for name, gx, gy, rot in LAKES:
        ax.text(gx, gy, name, ha="center", va="center", fontsize=7.5,
                color="#7fa8c2", style="italic", rotation=rot, zorder=3)

    if show_cities:
        for name, ((j, i), (dx, dy)) in CITY_ANCHORS.items():
            cx, cy = _centroid(_cell_polygon(nodes, j, i))
            px, py = cx + dx, cy + dy
            ax.scatter([px], [py], s=42, c="#1f2933", edgecolors="white",
                       linewidths=1.3, zorder=5)
            ax.text(px + 12, py, name, ha="left", va="center", fontsize=9,
                    fontweight="bold", color=INK, zorder=5)


# --------------------------------------------------------------------------- #
# Legends & bar chart
# --------------------------------------------------------------------------- #

def _draw_yield_legend(ax) -> None:
    ax.axis("off")
    grad = [[i / 255 for i in range(256)]]
    ax.imshow(grad, aspect="auto", cmap=RDBU_CMAP, extent=[0, 1, 0, 1], zorder=1)
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor=BORDER, lw=1))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, -0.55, f"◄ Low  {YIELD_MIN:.1f}", fontsize=8, color=SUBINK, ha="left")
    ax.text(0.5, -0.55, "5.0", fontsize=8, color=SUBINK, ha="center")
    ax.text(1.0, -0.55, f"{YIELD_MAX:.1f}+  High ►", fontsize=8, color=SUBINK, ha="right")
    ax.text(0.0, 1.55, "Winter Wheat Yield Efficiency (t/ha)", fontsize=9.5,
            fontweight="bold", color=INK, ha="left")


def _draw_quintile_legend(fig, x, y) -> None:
    ax = fig.add_axes([x, y, 0.155, 0.135]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 1.02, "Production quintiles", fontsize=9.5, fontweight="bold",
            color=INK, ha="left", va="bottom", transform=ax.transAxes)
    for k, (col, lab) in enumerate(zip(YLORRD, QUINTILE_LABELS)):
        yy = 0.80 - k * 0.19
        ax.add_patch(Rectangle((0.0, yy), 0.13, 0.14, facecolor=col,
                               edgecolor=BORDER, lw=0.8, transform=ax.transAxes))
        ax.text(0.17, yy + 0.07, lab, fontsize=8, color=INK, va="center",
                transform=ax.transAxes)


def _draw_bars(ax, counties) -> None:
    data = sorted(counties.values(), key=lambda c: c["prod"], reverse=True)[:12]
    prov_avg = sum(c["prod"] for c in counties.values()) / len(counties)
    data = data[::-1]  # matplotlib barh plots bottom-up; reverse so #1 is on top
    names = [c["name"] + (" ●" if c["pilot"] else "") for c in data]
    vals = [c["prod"] / 1000 for c in data]
    colors = [_bar_color(k / max(1, len(data) - 1)) for k in range(len(data))]

    ypos = range(len(data))
    ax.barh(list(ypos), vals, color=colors, edgecolor="white", linewidth=0.6, height=0.72)
    ax.set_yticks(list(ypos)); ax.set_yticklabels(names, fontsize=9)
    for k, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, k, f"{v:.0f}k", va="center", ha="left",
                fontsize=8, color=SUBINK)
    ax.axvline(prov_avg / 1000, color="#d7263d", lw=2, ls="--", zorder=5)
    ax.text(prov_avg / 1000, len(data) - 0.2, " Ontario Provincial Average",
            color="#d7263d", fontsize=9, fontweight="bold", ha="left", va="bottom")
    ax.text(prov_avg / 1000, len(data) - 0.7, f" ({prov_avg/1000:.0f}k MT)",
            color="#d7263d", fontsize=8, ha="left", va="bottom")
    ax.set_xlabel("Total production (thousand tonnes)", fontsize=9, color=SUBINK)
    ax.set_xlim(0, max(vals) * 1.16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(BORDER)
    ax.tick_params(colors=SUBINK, labelsize=8)
    ax.grid(axis="x", color="#eef1f4", zorder=0)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- #
# Assemble
# --------------------------------------------------------------------------- #

def build_figure(db_path: Path):
    counties = _assemble_counties(db_path)
    nodes = _lattice()
    fig = plt.figure(figsize=(16, 10.2), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Panel border cards (figure coords) ---- #
    panels = {
        "L": (0.023, 0.055, 0.278, 0.775),
        "C": (0.313, 0.055, 0.360, 0.775),
        "R": (0.688, 0.055, 0.289, 0.775),
    }
    titles = {"L": "Yield Efficiency", "C": "Total Production", "R": "County Benchmark"}
    for key, (x, y, w, h) in panels.items():
        fig.patches.append(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
            transform=fig.transFigure, facecolor="none", edgecolor=BORDER,
            linewidth=1.4, mutation_aspect=0.62, zorder=0))
        fig.text(x + 0.014, y + h - 0.03, titles[key], fontsize=14,
                 fontweight="bold", color=INK)

    # ---- Header ---- #
    fig.patches.append(plt.Circle((0.037, 0.945), 0.017, transform=fig.transFigure,
                                  facecolor=ACCENT, edgecolor="none", zorder=3))
    # Minimalist wheat glyph drawn on a small equal-aspect axes over the circle.
    ax_logo = fig.add_axes([0.0265, 0.927, 0.021, 0.036], zorder=4)
    ax_logo.axis("off"); ax_logo.set_xlim(-1, 1); ax_logo.set_ylim(-1.2, 1.2)
    ax_logo.plot([0, 0], [-0.9, 0.9], color="white", lw=1.6, solid_capstyle="round")
    for yy in (0.55, 0.15, -0.25):
        ax_logo.plot([0, -0.5], [yy, yy + 0.35], color="white", lw=1.4, solid_capstyle="round")
        ax_logo.plot([0, 0.5], [yy, yy + 0.35], color="white", lw=1.4, solid_capstyle="round")
    fig.text(0.058, 0.952, "FarmRisk", fontsize=21, fontweight="bold", color=INK, va="center")
    fig.text(0.140, 0.952, ".AI", fontsize=21, fontweight="bold", color=ACCENT, va="center")
    fig.text(0.060, 0.924, "ONTARIO AGRICULTURAL INTELLIGENCE", fontsize=9,
             color=SUBINK, fontweight="bold", va="center")
    fig.text(0.977, 0.955, "Winter Wheat Overview", fontsize=23, fontweight="bold",
             color=INK, ha="right", va="center")
    fig.text(0.977, 0.925, "Yield efficiency, total production and county benchmark — Southern Ontario",
             fontsize=11, color=SUBINK, ha="right", va="center")
    fig.add_artist(plt.Line2D([0.023, 0.977], [0.905, 0.905],
                              color=BORDER, lw=1, transform=fig.transFigure))

    # ---- KPI strip ---- #
    total_prod = sum(c["prod"] for c in counties.values())
    avg_yield = sum(c["yield"] for c in counties.values()) / len(counties)
    top = max(counties.values(), key=lambda c: c["prod"])
    kpis = [("COUNTIES MAPPED", f"{len(counties)}"),
            ("MODELLED PRODUCTION", f"{total_prod/1e6:.2f} M tonnes"),
            ("MEAN YIELD", f"{avg_yield:.1f} t/ha"),
            ("TOP PRODUCER", f'{top["name"]} · {top["prod"]/1000:.0f}k MT')]
    kx, kw = 0.023, 0.232
    for label, val in kpis:
        fig.patches.append(FancyBboxPatch(
            (kx, 0.845), kw, 0.045, boxstyle="round,pad=0.002,rounding_size=0.006",
            transform=fig.transFigure, facecolor="#f7f9fa", edgecolor=BORDER,
            linewidth=1, mutation_aspect=0.62, zorder=1))
        fig.text(kx + 0.010, 0.876, label, fontsize=8, color=SUBINK,
                 fontweight="bold", va="center")
        fig.text(kx + 0.010, 0.858, val, fontsize=13, color=INK, fontweight="bold",
                 va="center")
        kx += 0.238

    # ---- Left map (yield) ---- #
    ax_l = fig.add_axes([0.033, 0.185, 0.258, 0.58])
    fig.text(0.037, 0.788, "Winter Wheat Yield (Tonnes / Hectare)", fontsize=10,
             color=SUBINK)
    _draw_map(ax_l, nodes, counties, "yield", show_cities=False)
    ax_leg_l = fig.add_axes([0.045, 0.115, 0.232, 0.018])
    _draw_yield_legend(ax_leg_l)

    # ---- Center map (production) ---- #
    ax_c = fig.add_axes([0.320, 0.185, 0.345, 0.58])
    fig.text(0.327, 0.788, "Total Winter Wheat Production (Tonnes)", fontsize=10,
             color=SUBINK)
    _draw_map(ax_c, nodes, counties, "prod", show_cities=True)
    _draw_quintile_legend(fig, 0.327, 0.075)
    fig.text(0.505, 0.135, "● PILOT county — live OMAFRA data", fontsize=9,
             color=ACCENT, fontweight="bold")
    fig.text(0.505, 0.117, "Colour = production quintile;", fontsize=8.5, color=SUBINK)
    fig.text(0.505, 0.101, "boundaries stylised for clarity.", fontsize=8.5, color=SUBINK)

    # ---- Right bar chart ---- #
    ax_r = fig.add_axes([0.735, 0.115, 0.235, 0.63])
    fig.text(0.702, 0.788, "Top Producing Counties vs. Provincial Average",
             fontsize=10, color=SUBINK)
    _draw_bars(ax_r, counties)

    # ---- Footer ---- #
    fig.add_artist(plt.Line2D([0.023, 0.977], [0.045, 0.045], color=BORDER, lw=1,
                              transform=fig.transFigure))
    fig.text(0.023, 0.030, "Source: OMAFRA / StatCan", fontsize=10, color=SUBINK,
             fontweight="bold")
    fig.text(0.023, 0.014,
             "Pilot counties (Huron, Chatham-Kent, Perth) use live OMAFRA winter-wheat "
             "data; other counties are representative OMAFRA-scale estimates. Map geometry stylised.",
             fontsize=8, color="#9aa7b2")
    fig.text(0.977, 0.022, "FarmRisk.AI — Agricultural Intelligence", fontsize=9,
             color=SUBINK, fontweight="bold", ha="right")
    return fig


def render(db_path: Path, out_path: Path) -> List[Path]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = build_figure(db_path)
    written = []
    png = out_path.with_suffix(".png")
    fig.savefig(png, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    written.append(png)
    svg = out_path.with_suffix(".svg")
    fig.savefig(svg, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    written.append(svg)
    plt.close(fig)
    for p in written:
        LOGGER.info("Wrote %s", p)
    return written


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate the Winter-Wheat Overview infographic.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    paths = render(args.db, args.out)
    print("\nFarmRisk.AI — winter-wheat infographic written:")
    for p in paths:
        print(f"  {p}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
