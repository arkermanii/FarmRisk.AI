"""
FarmRisk.AI — Analytics: Agricultural Risk Analyzer.

Quantifies winter-wheat yield risk for the active Ontario counties from the
ingested panel in ``data/farmrisk.db``. This module implements **Phase 1 — Risk
Baselining** of the risk roadmap and is structured so later phases (climate
attribution, Monte-Carlo forecasting, consolidated reporting) attach as
additional methods on :class:`RiskAnalyzer` and additional blocks in the JSON.

Phase 1 metrics, per county:
  * Detrended yield volatility (coefficient of variation, CV).
  * 10th-percentile Value-at-Risk (VaR) yield threshold and the implied
    shortfall vs. the current expected (trend) yield.
  * Catastrophic tail risk: Conditional VaR / Expected Shortfall (mean severity
    of the worst-decile years) plus the historical frequency of a catastrophic
    loss (yield below a configurable fraction of expected).

Methodology — why detrend first (engine non-stationarity rule):
    Ontario winter-wheat yields carry a strong upward technological trend
    (genetics + agronomy). Computing volatility or VaR on raw yields would
    conflate that deterministic climb with genuine risk and overstate it. So a
    per-county linear trend ``yield ~ a + b·year`` is fitted, the residuals
    (the climate/idiosyncratic shocks) are isolated, and the risk distribution
    is re-centred on the **current** expected yield (the trend value at the most
    recent year). Every metric is therefore forward-looking and non-stationary,
    not anchored to a stale historical mean.

Provenance contract: real risk uses ``data_source = 'OMAFRA'`` only (see the
data dictionary's Downstream Consumption Contract). ``--source MOCK`` is offered
for pipeline testing against the synthetic baseline.

CLI:
    python -m src.analytics.risk_analyzer --source REAL
    python -m src.analytics.risk_analyzer --source REAL --out data/risk_baseline.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths, constants & logging
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "farmrisk.db"
DEFAULT_OUT_PATH = DATA_DIR / "risk_baseline.json"

LOGGER = logging.getLogger("farmrisk.analytics.risk")

# Provenance tag per --source choice (yield side).
YIELD_SOURCE: Dict[str, str] = {"REAL": "OMAFRA", "MOCK": "MOCK"}

# VaR confidence: the lower-tail percentile that defines the threshold.
VAR_PERCENTILE = 10.0           # 10th-percentile "1-in-10 bad year"
# A year is "catastrophic" if realised yield falls below this fraction of the
# current expected (trend) yield.
CATASTROPHIC_RATIO = 0.75       # >25% shortfall vs. expected
MIN_OBS = 5                     # below this, trend-based stats are unreliable


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #

@dataclass
class CountyRiskBaseline:
    """Phase-1 baseline metrics for a single county (JSON-serialisable)."""
    unit_id: int
    county_name: str
    n_years: int
    first_year: int
    last_year: int

    # Central tendency / trend.
    mean_yield_t_ha: float
    trend_slope_t_ha_per_yr: float
    expected_yield_t_ha: float          # fitted trend value at last_year

    # Volatility.
    resid_std_t_ha: float               # std of detrended residuals
    cv_detrended_pct: float             # resid_std / mean_yield  (the risk CV)
    cv_raw_pct: float                   # std(raw) / mean  (for comparison)

    # Value at Risk (lower tail of the forward-looking distribution).
    var_percentile: float
    var_yield_t_ha: float               # P10 yield level
    var_shortfall_t_ha: float           # expected - P10
    var_shortfall_pct: float            # shortfall as % of expected

    # Catastrophic tail risk.
    cvar_yield_t_ha: float              # mean yield in the worst decile (ES)
    cvar_shortfall_t_ha: float          # expected - CVaR
    cvar_shortfall_pct: float
    catastrophic_threshold_t_ha: float  # CATASTROPHIC_RATIO * expected
    catastrophic_freq_pct: float        # historical % of years below threshold
    worst_year: int
    worst_year_yield_t_ha: float


# --------------------------------------------------------------------------- #
# RiskAnalyzer
# --------------------------------------------------------------------------- #

class RiskAnalyzer:
    """Loads the yield panel and computes per-county risk baselines.

    Usage::

        ra = RiskAnalyzer(db_path="data/farmrisk.db", source="REAL")
        report = ra.build_report()      # dict, ready for json.dump
        ra.export(report, "data/risk_baseline.json")
    """

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        source: str = "REAL",
        var_percentile: float = VAR_PERCENTILE,
        catastrophic_ratio: float = CATASTROPHIC_RATIO,
    ) -> None:
        self.db_path = Path(db_path)
        self.source = source.upper()
        if self.source not in YIELD_SOURCE:
            raise ValueError(f"source must be one of {list(YIELD_SOURCE)}; got {source!r}")
        self.var_percentile = float(var_percentile)
        self.catastrophic_ratio = float(catastrophic_ratio)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}.")

    # ------------------------------------------------------------------ #
    # Data access
    # ------------------------------------------------------------------ #

    def load_yield_panel(self) -> pd.DataFrame:
        """Load the contract-filtered yield panel joined to county names.

        Uses ``spatial_units.county_name`` (the real column) and pins the yield
        provenance with a bound parameter so REAL and MOCK never mix.
        """
        yield_src = YIELD_SOURCE[self.source]
        sql = """
            SELECT s.unit_id, s.county_name, y.crop_year, y.yield_t_ha
            FROM   spatial_units s
            JOIN   historical_yields y ON y.unit_id = s.unit_id
            WHERE  y.data_source = ?
            ORDER  BY s.unit_id, y.crop_year
        """
        with sqlite3.connect(str(self.db_path)) as conn:
            df = pd.read_sql(sql, conn, params=(yield_src,))
        if df.empty:
            raise RuntimeError(
                f"No yields for source={self.source} (data_source='{yield_src}'). "
                "Has the loader been run?"
            )
        LOGGER.info("Loaded %d %s yield rows across %d counties.",
                    len(df), self.source, df["unit_id"].nunique())
        return df

    # ------------------------------------------------------------------ #
    # Core metric computation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _fit_trend(years: np.ndarray, yields: np.ndarray) -> Tuple[float, float]:
        """Fit a linear technological trend; return (slope, intercept)."""
        if len(years) >= 2 and np.ptp(years) > 0:
            slope, intercept = np.polyfit(years, yields, 1)
            return float(slope), float(intercept)
        return 0.0, float(yields.mean())

    def compute_county_baseline(self, grp: pd.DataFrame) -> CountyRiskBaseline:
        """Compute all Phase-1 metrics for one county's yield series.

        The risk distribution is the set of *detrended* residuals re-centred on
        the current expected (trend) yield, so VaR and CVaR describe risk around
        today's productivity, not the 21-year average.
        """
        grp = grp.sort_values("crop_year")
        years = grp["crop_year"].to_numpy(dtype=float)
        yld = grp["yield_t_ha"].to_numpy(dtype=float)
        n = len(yld)

        slope, intercept = self._fit_trend(years, yld)
        trend = intercept + slope * years
        residuals = yld - trend
        mean_yield = float(yld.mean())
        expected_yield = float(intercept + slope * years.max())  # current trend level

        # Volatility: detrended std is the genuine risk; raw CV shown for contrast.
        resid_std = float(np.std(residuals, ddof=1)) if n > 1 else 0.0
        cv_detrended = (resid_std / mean_yield * 100.0) if mean_yield else 0.0
        cv_raw = (float(np.std(yld, ddof=1)) / mean_yield * 100.0) if (n > 1 and mean_yield) else 0.0

        # Forward-looking distribution: today's expected yield + historical shocks.
        risk_dist = expected_yield + residuals

        # Value at Risk: lower-tail percentile of the forward distribution.
        var_yield = float(np.percentile(risk_dist, self.var_percentile))
        var_shortfall = max(0.0, expected_yield - var_yield)

        # Conditional VaR / Expected Shortfall: mean of the worst-decile outcomes.
        tail = risk_dist[risk_dist <= var_yield]
        cvar_yield = float(tail.mean()) if tail.size else var_yield
        cvar_shortfall = max(0.0, expected_yield - cvar_yield)

        # Catastrophic frequency on the *observed* series (vs. its own trend),
        # i.e. how often realised yield fell below CATASTROPHIC_RATIO of trend.
        cat_threshold_series = self.catastrophic_ratio * trend
        catastrophic_freq = float(np.mean(yld < cat_threshold_series) * 100.0)
        worst_idx = int(np.argmin(yld))

        return CountyRiskBaseline(
            unit_id=int(grp["unit_id"].iloc[0]),
            county_name=str(grp["county_name"].iloc[0]),
            n_years=n,
            first_year=int(years.min()),
            last_year=int(years.max()),
            mean_yield_t_ha=round(mean_yield, 4),
            trend_slope_t_ha_per_yr=round(slope, 4),
            expected_yield_t_ha=round(expected_yield, 4),
            resid_std_t_ha=round(resid_std, 4),
            cv_detrended_pct=round(cv_detrended, 2),
            cv_raw_pct=round(cv_raw, 2),
            var_percentile=self.var_percentile,
            var_yield_t_ha=round(var_yield, 4),
            var_shortfall_t_ha=round(var_shortfall, 4),
            var_shortfall_pct=round(var_shortfall / expected_yield * 100.0, 2) if expected_yield else 0.0,
            cvar_yield_t_ha=round(cvar_yield, 4),
            cvar_shortfall_t_ha=round(cvar_shortfall, 4),
            cvar_shortfall_pct=round(cvar_shortfall / expected_yield * 100.0, 2) if expected_yield else 0.0,
            catastrophic_threshold_t_ha=round(self.catastrophic_ratio * expected_yield, 4),
            catastrophic_freq_pct=round(catastrophic_freq, 2),
            worst_year=int(years[worst_idx]),
            worst_year_yield_t_ha=round(float(yld[worst_idx]), 4),
        )

    def compute_baselines(self) -> List[CountyRiskBaseline]:
        """Compute baselines for every county with enough observations."""
        panel = self.load_yield_panel()
        results: List[CountyRiskBaseline] = []
        for unit_id, grp in panel.groupby("unit_id"):
            if len(grp) < MIN_OBS:
                LOGGER.warning("Skipping unit_id=%s: only %d obs (< %d).",
                               unit_id, len(grp), MIN_OBS)
                continue
            baseline = self.compute_county_baseline(grp)
            results.append(baseline)
            LOGGER.info("  %-13s CV=%.1f%%  VaR(P%g)=%.2f t/ha  CVaR=%.2f t/ha  cat=%.0f%%",
                        baseline.county_name, baseline.cv_detrended_pct,
                        baseline.var_percentile, baseline.var_yield_t_ha,
                        baseline.cvar_yield_t_ha, baseline.catastrophic_freq_pct)
        if not results:
            raise RuntimeError("No counties had enough data for a baseline.")
        return results

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #

    def build_report(self) -> dict:
        """Assemble the JSON-ready Phase-1 report with run metadata."""
        baselines = self.compute_baselines()
        return {
            "report": "farmrisk_risk_baseline",
            "phase": 1,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": self.source,
            "yield_data_source": YIELD_SOURCE[self.source],
            "parameters": {
                "var_percentile": self.var_percentile,
                "catastrophic_ratio": self.catastrophic_ratio,
                "detrended": True,
                "distribution": "expected_trend_yield + detrended_residuals",
            },
            "counties": [asdict(b) for b in baselines],
        }

    @staticmethod
    def export(report: dict, out_path: Path) -> Path:
        """Write the report to pretty-printed JSON for the dashboard."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        LOGGER.info("Risk baseline written to %s", out_path)
        return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FarmRisk.AI risk baseline (Phase 1): CV, VaR and tail risk."
    )
    p.add_argument("--source", choices=["REAL", "MOCK"], default="REAL",
                   help="Provenance view: REAL (OMAFRA) or MOCK.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH,
                   help=f"SQLite database path (default: {DEFAULT_DB_PATH}).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH,
                   help=f"Output JSON path (default: {DEFAULT_OUT_PATH}).")
    p.add_argument("--var-percentile", type=float, default=VAR_PERCENTILE,
                   help="Lower-tail percentile for VaR (default: 10).")
    p.add_argument("--catastrophic-ratio", type=float, default=CATASTROPHIC_RATIO,
                   help="Catastrophe = yield below this fraction of expected (default: 0.75).")
    p.add_argument("--quiet", action="store_true", help="Suppress INFO logs.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        analyzer = RiskAnalyzer(
            db_path=args.db, source=args.source,
            var_percentile=args.var_percentile,
            catastrophic_ratio=args.catastrophic_ratio,
        )
        report = analyzer.build_report()
        analyzer.export(report, args.out)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        LOGGER.error("Risk baseline aborted: %s", exc)
        return 1

    # Console summary table.
    rows = report["counties"]
    print(f"\nFarmRisk.AI — Risk Baseline ({report['source']} / "
          f"{report['yield_data_source']}), {report['generated_utc']}\n")
    hdr = f"{'County':<14}{'CV%':>7}{'Exp t/ha':>10}{'VaR P10':>9}{'Shortf%':>9}{'CVaR':>8}{'Cat%':>7}"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['county_name']:<14}{r['cv_detrended_pct']:>7.1f}{r['expected_yield_t_ha']:>10.2f}"
              f"{r['var_yield_t_ha']:>9.2f}{r['var_shortfall_pct']:>9.1f}"
              f"{r['cvar_yield_t_ha']:>8.2f}{r['catastrophic_freq_pct']:>7.0f}")
    print(f"\nJSON report: {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
