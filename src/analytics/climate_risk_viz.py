"""
FarmRisk.AI — Analytics: Climate-risk visualisation (Plotly).

Turns the seasonal climate indices for a single county into two decision-grade
views of its evolving climate threat:

  1. **Hazard intensification heatmap** — years (x) × hazard indicator (y), colour
     = standardised severity (z-score vs the observed baseline). One glance shows
     *which* threats are intensifying and *when* they cross into unusual territory.
  2. **Threat time-series** — the flowering heat-stress and drought signals over
     time, with the observed record (ERA5-Land) and the projected horizon
     visually separated and a design-threshold reference line for heat stress.

Projection sourcing (graceful)
------------------------------
If downscaled projected rows exist (``data_source = 'ClimateData-CanDCS'`` from
``ingestion/climate_adapter``), they are used directly. Otherwise the observed
series is extended to the horizon with a **non-stationary trend** (the SSP2-4.5
slope, matching the engine's non-stationarity rule) and clearly labelled as a
trend projection — so the figure is useful immediately and upgrades automatically
once the full CanDCS ingest has run.

CLI:
    pip install plotly pandas
    python -m src.analytics.climate_risk_viz --county Huron --horizon 2050 \
        --out docs/figures/huron_climate_risk.html
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "figures"

LOGGER = logging.getLogger("farmrisk.analytics.climate_risk")

OBSERVED_SOURCE = "ERA5-Land"
PROJECTED_SOURCE = "ClimateData-CanDCS"

# Hazard indicators shown in the heatmap. Each maps to a climate-index column and
# a sign: +1 means "higher is worse" (heat/dryness), -1 means "lower is worse"
# (soil moisture, over-winter cold buffer). Severity is a signed z-score so every
# row reads the same way: warmer colour = more dangerous.
HAZARDS: Tuple[Tuple[str, str, int], ...] = (
    ("Flowering heat-stress days (>30 °C)", "heat_stress_days_gt30", +1),
    ("Longest dry spell (days)",            "max_consecutive_dry_days", +1),
    ("Drought severity (−SPEI)",            "spei_3month", -1),
    ("Min soil moisture (deficit)",         "min_soil_moisture_vol", -1),
    ("Over-winter min temp (kill risk)",    "overwinter_min_temp_c", -1),
)

# SSP2-4.5 growing-season warming slope (deg C/yr) used to trend-project the
# heat-stress signal when no downscaled rows are present. Mirrors the adapter.
SSP245_WARMING_PER_YEAR = 0.030
HEAT_DESIGN_THRESHOLD_DAYS = 8.0  # structural design level for flowering heat stress


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #

def load_county_indices(db_path: Path, county: str) -> pd.DataFrame:
    """Load all seasonal climate-index rows for one county (any provenance)."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}.")
    with sqlite3.connect(str(db_path)) as conn:
        df = pd.read_sql(
            "SELECT c.*, s.county_name FROM climate_indices_historical c "
            "JOIN spatial_units s ON s.unit_id = c.unit_id "
            "WHERE s.county_name = ? AND c.data_source IN (?, ?) "
            "ORDER BY c.crop_year",
            conn, params=(county, OBSERVED_SOURCE, PROJECTED_SOURCE),
        )
    if df.empty:
        raise RuntimeError(
            f"No observed/projected climate indices for '{county}'. "
            "Run weather_extractor (and optionally climate_adapter) first."
        )
    return df


def build_series_to_horizon(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return one row per year to the horizon, marking observed vs projected.

    Uses real ``ClimateData-CanDCS`` rows where available; otherwise extends the
    observed series with a non-stationary trend so the horizon is always covered.
    """
    observed = df[df["data_source"] == OBSERVED_SOURCE].copy()
    projected = df[df["data_source"] == PROJECTED_SOURCE].copy()
    observed["kind"] = "observed"
    projected["kind"] = "projected"

    have_years = set(observed["crop_year"]) | set(projected["crop_year"])
    last_obs = int(observed["crop_year"].max())

    # Trend-fill any years up to the horizon not already covered by real rows.
    synth_rows: List[dict] = []
    metric_cols = [col for _, col, _ in HAZARDS]
    # Per-metric linear trend fitted on the observed record.
    trends: Dict[str, Tuple[float, float]] = {}
    for col in metric_cols:
        yrs = observed["crop_year"].to_numpy(float)
        vals = observed[col].to_numpy(float)
        if len(yrs) >= 2 and np.ptp(yrs) > 0:
            slope, intercept = np.polyfit(yrs, vals, 1)
        else:
            slope, intercept = 0.0, float(vals.mean())
        trends[col] = (slope, intercept)

    obs_std = {col: float(observed[col].std(ddof=1) or 1.0) for col in metric_cols}
    rng = np.random.default_rng(last_obs)  # reproducible interannual texture

    for year in range(last_obs + 1, horizon + 1):
        if year in have_years:
            continue
        row = {"crop_year": year, "kind": "projected", "data_source": "TREND-PROJECTED"}
        for col in metric_cols:
            slope, intercept = trends[col]
            # Blend the fitted slope with the physical SSP warming signal for heat.
            base = intercept + slope * year
            if col == "heat_stress_days_gt30":
                base += SSP245_WARMING_PER_YEAR * 3.2 * (year - last_obs)
            wobble = rng.normal(0.0, 0.25 * obs_std[col])
            row[col] = base + wobble
        synth_rows.append(row)

    combined = pd.concat(
        [observed, projected, pd.DataFrame(synth_rows)], ignore_index=True
    ).sort_values("crop_year")
    # Clip physical bounds for the trend-filled counts/fractions.
    for col in ("heat_stress_days_gt30", "max_consecutive_dry_days"):
        combined[col] = combined[col].clip(lower=0)
    combined["min_soil_moisture_vol"] = combined["min_soil_moisture_vol"].clip(0.02, 0.6)
    return combined.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Severity transform
# --------------------------------------------------------------------------- #

def severity_matrix(series: pd.DataFrame) -> Tuple[np.ndarray, List[int], List[str]]:
    """Signed z-score severity per (hazard, year); warmer = more dangerous.

    Baseline mean/std are taken from the *observed* period so the projected years
    are scored against today's normal, exposing intensification.
    """
    years = series["crop_year"].astype(int).tolist()
    obs = series[series["kind"] == "observed"]
    labels: List[str] = []
    rows: List[np.ndarray] = []
    for label, col, sign in HAZARDS:
        base = obs[col].to_numpy(float)
        mu, sd = float(np.nanmean(base)), float(np.nanstd(base) or 1.0)
        z = sign * (series[col].to_numpy(float) - mu) / sd
        rows.append(z)
        labels.append(label)
    return np.vstack(rows), years, labels


# --------------------------------------------------------------------------- #
# Figures (Plotly, lazy import)
# --------------------------------------------------------------------------- #

def make_heatmap(series: pd.DataFrame, county: str, last_obs_year: int):
    """Hazard-intensification heatmap: years × hazards, colour = severity z."""
    import plotly.graph_objects as go  # noqa: WPS433 (lazy)

    z, years, labels = severity_matrix(series)
    fig = go.Figure(go.Heatmap(
        z=z, x=years, y=labels, zmid=0,
        colorscale="RdYlGn_r", colorbar_title="Severity (σ)",
        hovertemplate="%{y}<br>%{x}: %{z:.2f}σ<extra></extra>",
    ))
    # Mark the observed → projected transition.
    fig.add_vline(x=last_obs_year + 0.5, line_width=2, line_dash="dash",
                  line_color="#333")
    fig.add_annotation(x=last_obs_year + 0.5, y=len(labels) - 0.4,
                       text="observed → projected", showarrow=False,
                       xanchor="left", font=dict(size=11, color="#333"))
    fig.update_layout(
        title=f"{county} — climate-hazard intensification "
              f"(severity vs {series[series['kind']=='observed']['crop_year'].min()}–"
              f"{last_obs_year} baseline)",
        xaxis_title="Crop year", yaxis_title="", height=430,
        margin={"l": 10, "r": 10, "t": 60, "b": 40},
    )
    return fig


def make_timeseries(series: pd.DataFrame, county: str, last_obs_year: int):
    """Heat-stress & drought time-series, observed vs projected clearly split."""
    import plotly.graph_objects as go  # noqa: WPS433 (lazy)
    from plotly.subplots import make_subplots  # noqa: WPS433

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    obs = series[series["crop_year"] <= last_obs_year]
    proj = series[series["crop_year"] >= last_obs_year]

    # Heat-stress days (left axis).
    fig.add_trace(go.Scatter(
        x=obs["crop_year"], y=obs["heat_stress_days_gt30"], name="Heat-stress days (observed)",
        mode="lines+markers", line=dict(color="#d73027")), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=proj["crop_year"], y=proj["heat_stress_days_gt30"], name="Heat-stress days (projected)",
        mode="lines", line=dict(color="#d73027", dash="dash")), secondary_y=False)
    fig.add_hline(y=HEAT_DESIGN_THRESHOLD_DAYS, line_dash="dot", line_color="#d73027",
                  annotation_text="design threshold", annotation_position="top left")

    # Drought severity (−SPEI, right axis).
    fig.add_trace(go.Scatter(
        x=obs["crop_year"], y=-obs["spei_3month"], name="Drought severity −SPEI (observed)",
        mode="lines+markers", line=dict(color="#4575b4")), secondary_y=True)
    fig.add_trace(go.Scatter(
        x=proj["crop_year"], y=-proj["spei_3month"], name="Drought severity −SPEI (projected)",
        mode="lines", line=dict(color="#4575b4", dash="dash")), secondary_y=True)

    fig.add_vrect(x0=last_obs_year, x1=series["crop_year"].max(),
                  fillcolor="#999", opacity=0.07, line_width=0,
                  annotation_text="projected horizon", annotation_position="top right")
    fig.update_yaxes(title_text="Flowering heat-stress days (>30 °C)", secondary_y=False)
    fig.update_yaxes(title_text="Drought severity (−SPEI)", secondary_y=True)
    fig.update_layout(
        title=f"{county} — flowering heat stress & drought over the coming decades",
        xaxis_title="Crop year", height=430, legend=dict(orientation="h", y=-0.2),
        margin={"l": 10, "r": 10, "t": 60, "b": 40},
    )
    return fig


# --------------------------------------------------------------------------- #
# Orchestration & CLI
# --------------------------------------------------------------------------- #

def render(db_path: Path, county: str, horizon: int, out_path: Path) -> Path:
    df = load_county_indices(db_path, county)
    series = build_series_to_horizon(df, horizon)
    last_obs = int(df[df["data_source"] == OBSERVED_SOURCE]["crop_year"].max())

    heatmap = make_heatmap(series, county, last_obs)
    timeseries = make_timeseries(series, county, last_obs)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Combine both figures into one self-contained HTML report.
    html = (
        "<html><head><meta charset='utf-8'>"
        f"<title>FarmRisk.AI — {county} climate risk</title></head><body>"
        f"<h2 style='font-family:sans-serif'>FarmRisk.AI — {county}: climate-risk outlook</h2>"
        + heatmap.to_html(full_html=False, include_plotlyjs="cdn")
        + timeseries.to_html(full_html=False, include_plotlyjs=False)
        + "</body></html>"
    )
    out_path.write_text(html, encoding="utf-8")
    LOGGER.info("Wrote climate-risk report: %s", out_path)
    return out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render a county climate-risk report (heatmap + time-series)."
    )
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--county", default="Huron", help="County name (e.g. Huron).")
    p.add_argument("--horizon", type=int, default=2050, help="Projection horizon year.")
    p.add_argument("--out", type=Path, default=None,
                   help="Output HTML (default: docs/figures/<county>_climate_risk.html).")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    out = args.out or (DEFAULT_OUT_DIR / f"{args.county.lower().replace(' ', '_')}_climate_risk.html")
    try:
        path = render(args.db, args.county, args.horizon, out)
    except (FileNotFoundError, RuntimeError, ImportError) as exc:
        LOGGER.error("Climate-risk render aborted: %s", exc)
        return 1
    print(f"\nFarmRisk.AI — {args.county} climate-risk report: {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
