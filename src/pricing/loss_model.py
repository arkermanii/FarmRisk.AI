"""
FarmRisk.AI — Pricing: Probabilistic Loss & Resilience Model (Phase 3b).

Turns an insured asset into a **loss distribution** and a **resilience score** —
the two outputs of ``POST /v1/risk-score``. It is the quantitative core the API
sits on top of.

Method
------
1. *Non-stationary potential yield.* From the county's historical panel we fit a
   technology trend (OLS on ``yield_t_ha`` vs year) and project the attainable
   yield forward to the coverage year. This is the moving baseline the engine
   spec demands — never a flat historical mean.

2. *Shock distribution.* Historical **relative anomalies** (realised / potential
   − 1) are the empirical climate-shock sample. A forward-looking severity
   intensifier stretches the *downside* of that sample toward the coverage year,
   encoding the compounding-hazard assumption (bad years get worse under
   warming). The intensifier is driven by an IPCC/NGFS-style slope, so replacing
   one number re-scenarios the whole loss curve.

3. *Monte Carlo.* We bootstrap the (intensified) anomalies, convert each draw to
   a simulated revenue, and compute the indemnity of a revenue-protection
   structure (payout when revenue falls below a coverage guarantee). This yields
   an empirical loss distribution.

4. *Tail (EVT).* A Generalized Pareto Distribution is fitted (via
   ``pricing.backtest.fit_gpd``) to the peaks-over-threshold of the loss sample,
   giving return-period losses (1-in-N-year probable maximum loss) that a thin
   Monte Carlo tail estimates poorly on its own.

5. *Resilience score.* A bounded 0–100 index (higher = more resilient) blending
   the expected loss ratio and the tail severity through a documented, monotone
   transform.

Everything is numpy-only; SciPy is used opportunistically by the GPD fitter.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.pricing.backtest import fit_gpd, ols_trend, GPDFit

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.pricing.loss_model")

# Representative farmgate wheat price (CAD/t); overridable per call.
DEFAULT_PRICE_CAD_PER_T = 285.0


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #

@dataclass
class LossModelParameters:
    """Configuration for the probabilistic loss simulation."""

    coverage_level: float = 0.85          # revenue guarantee (85% of expected)
    price_cad_per_t: float = DEFAULT_PRICE_CAD_PER_T
    # When True, resolve the real farmgate price from the commodity_prices table
    # (populated by the prices connector), falling back to price_cad_per_t if no
    # price data is present — so behaviour is unchanged until prices are loaded.
    use_market_price: bool = True
    n_simulations: int = 20_000
    # Non-stationary downside intensifier: extra fractional severity applied to
    # negative anomalies per year beyond the trend reference year. 0.010 -> a
    # 1-in-X drought is ~1% deeper for each year of warming.
    downside_intensify_per_year: float = 0.010
    trend_reference_year: int = 2020
    tail_threshold_pctile: float = 90.0   # peaks-over-threshold cut for the GPD
    tail_return_periods: Tuple[float, ...] = (5.0, 10.0, 25.0, 50.0, 100.0)
    random_seed: int = 20260715


@dataclass
class AssetExposure:
    """The insured asset the loss model prices."""

    asset_code: str
    unit_id: int
    crop_id: str
    area_ha: float
    coverage_year: int
    # If None, expected revenue is derived from projected potential yield.
    sum_insured_cad: Optional[float] = None
    grid_offset_km: float = 0.0           # spatial basis-risk proxy


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #

@dataclass
class LossDistribution:
    asset_code: str
    unit_id: int
    crop_id: str
    coverage_year: int
    potential_yield_t_ha: float
    expected_yield_t_ha: float
    price_cad_per_t: float
    expected_revenue_cad: float
    coverage_guarantee_cad: float
    sum_insured_cad: float
    expected_loss_cad: float               # E[indemnity] — the pure premium
    expected_loss_ratio: float             # E[loss] / sum_insured
    prob_of_loss: float                    # P(indemnity > 0)
    loss_cv: float                         # coefficient of variation of loss
    value_at_risk: Dict[str, float]        # return-period PML from EVT
    gpd_tail: Optional[dict]
    resilience_score: float                # 0..100 (higher = more resilient)
    n_simulations: int
    provenance: Dict[str, object]

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("expected_loss_cad", "expected_revenue_cad", "coverage_guarantee_cad",
                  "sum_insured_cad"):
            d[k] = round(d[k], 2)
        d["expected_loss_ratio"] = round(d["expected_loss_ratio"], 6)
        d["resilience_score"] = round(d["resilience_score"], 2)
        return d


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

class ProbabilisticLossModel:
    """Monte-Carlo revenue-loss model with a non-stationary shock distribution."""

    def __init__(self, params: Optional[LossModelParameters] = None) -> None:
        self.params = params or LossModelParameters()

    # -- data ---------------------------------------------------------------- #

    def _load_unit_yields(
        self, conn: sqlite3.Connection, unit_id: int, crop_id: str, data_source: str
    ) -> pd.DataFrame:
        df = pd.read_sql_query(
            "SELECT crop_year, yield_t_ha FROM historical_yields "
            "WHERE unit_id = ? AND crop_type = ? AND data_source = ? "
            "ORDER BY crop_year",
            conn, params=(unit_id, crop_id, data_source),
        )
        if len(df) < 5:
            raise RuntimeError(
                f"Insufficient yield history for unit {unit_id} / {crop_id} "
                f"(need >= 5 years, have {len(df)})."
            )
        return df

    # -- core ---------------------------------------------------------------- #

    def simulate(
        self,
        exposure: AssetExposure,
        db_path: Path = DEFAULT_DB_PATH,
        data_source: str = "MOCK",
    ) -> LossDistribution:
        p = self.params
        conn = sqlite3.connect(str(db_path))
        try:
            hist = self._load_unit_yields(conn, exposure.unit_id, exposure.crop_id, data_source)
        finally:
            conn.close()

        years = hist["crop_year"].to_numpy(dtype="float64")
        yields = hist["yield_t_ha"].to_numpy(dtype="float64")

        # 1. Non-stationary potential yield projected to the coverage year.
        slope, intercept = ols_trend(years, yields)
        potential_hist = slope * years + intercept
        potential_cov = float(slope * exposure.coverage_year + intercept)
        potential_cov = max(potential_cov, 0.1)

        # 2. Empirical relative anomalies about the moving baseline.
        rel_anom = yields / np.clip(potential_hist, 1e-6, None) - 1.0

        # 3. Forward severity intensifier on the downside only.
        years_ahead = max(0, exposure.coverage_year - p.trend_reference_year)
        intensify = 1.0 + p.downside_intensify_per_year * years_ahead

        # 4. Monte Carlo.
        rng = np.random.default_rng(p.random_seed)
        draws = rng.choice(rel_anom, size=p.n_simulations, replace=True)
        draws = np.where(draws < 0.0, draws * intensify, draws)
        sim_yield = np.clip(potential_cov * (1.0 + draws), 0.0, None)

        # Resolve the farmgate price: the real market price from the DB if
        # available (populated by the prices connector), else the configured
        # constant. Kept local so the connector import is optional.
        price = p.price_cad_per_t
        price_source = "constant"
        if p.use_market_price:
            try:
                from src.ingestion.connectors.prices_statcan import latest_price
                resolved = latest_price(db_path, exposure.crop_id,
                                        on_or_before_year=exposure.coverage_year,
                                        fallback=p.price_cad_per_t)
                if resolved != p.price_cad_per_t:
                    price_source = "commodity_prices"
                price = resolved
            except Exception as exc:  # never let pricing lookup break a run
                LOGGER.warning("Market price lookup failed (%s); using constant.", exc)
        expected_revenue = potential_cov * price * exposure.area_ha
        sim_revenue = sim_yield * price * exposure.area_ha

        guarantee = p.coverage_level * expected_revenue
        sum_insured = exposure.sum_insured_cad if exposure.sum_insured_cad else guarantee
        indemnity = np.clip(guarantee - sim_revenue, 0.0, sum_insured)

        expected_loss = float(indemnity.mean())
        expected_loss_ratio = expected_loss / max(sum_insured, 1e-6)
        prob_loss = float(np.mean(indemnity > 0.0))
        loss_std = float(indemnity.std())
        loss_cv = loss_std / expected_loss if expected_loss > 1e-9 else 0.0

        # 5. EVT tail of the loss distribution.
        threshold = float(np.percentile(indemnity, p.tail_threshold_pctile))
        gpd = fit_gpd(indemnity, threshold)
        exceed_rate = float(np.mean(indemnity > threshold))
        var: Dict[str, float] = {}
        if gpd is not None:
            for rp in p.tail_return_periods:
                var[f"pml_{int(rp)}yr_cad"] = round(
                    gpd.return_level(exceed_rate, rp), 2
                )
        else:
            # Fall back to empirical quantiles if the tail is too thin to fit.
            for rp in p.tail_return_periods:
                q = 1.0 - 1.0 / rp
                var[f"pml_{int(rp)}yr_cad"] = round(float(np.quantile(indemnity, q)), 2)

        resilience = self._resilience_score(
            expected_loss_ratio, var, sum_insured, exposure.grid_offset_km
        )

        provenance = {
            "method": "non_stationary_monte_carlo_revenue_protection",
            "n_history_years": int(len(years)),
            "tech_trend_slope_t_ha_per_year": round(slope, 5),
            "potential_yield_coverage_year": round(potential_cov, 4),
            "downside_intensifier": round(intensify, 4),
            "years_ahead_of_reference": years_ahead,
            "coverage_level": p.coverage_level,
            "price_cad_per_t": round(price, 2),
            "price_source": price_source,
            "tail_fit": gpd.method if gpd else "empirical_quantile",
            "explainability": (
                "E[loss] is the mean simulated indemnity of an 85% revenue "
                "guarantee; the shock sample is historical relative yield "
                "anomalies about a forward-projected technology baseline, with "
                "downside severity intensified toward the coverage year."
            ),
        }

        return LossDistribution(
            asset_code=exposure.asset_code,
            unit_id=exposure.unit_id,
            crop_id=exposure.crop_id,
            coverage_year=exposure.coverage_year,
            potential_yield_t_ha=round(potential_cov, 4),
            expected_yield_t_ha=round(float(sim_yield.mean()), 4),
            price_cad_per_t=price,
            expected_revenue_cad=expected_revenue,
            coverage_guarantee_cad=guarantee,
            sum_insured_cad=sum_insured,
            expected_loss_cad=expected_loss,
            expected_loss_ratio=expected_loss_ratio,
            prob_of_loss=round(prob_loss, 4),
            loss_cv=round(loss_cv, 4),
            value_at_risk=var,
            gpd_tail=gpd.to_dict() if gpd else None,
            resilience_score=resilience,
            n_simulations=p.n_simulations,
            provenance=provenance,
        )

    # -- resilience mapping -------------------------------------------------- #

    @staticmethod
    def _resilience_score(
        expected_loss_ratio: float,
        var: Dict[str, float],
        sum_insured: float,
        grid_offset_km: float,
    ) -> float:
        """Map risk to a bounded 0–100 resilience index (higher = more resilient).

        Blends three explainable drivers, each normalised to [0, 1]:
          * expected loss ratio (chronic risk),
          * the 1-in-50-year PML as a fraction of sum insured (tail risk),
          * spatial basis risk (grid offset), a small penalty.
        A single exponential decay keeps the score monotone and bounded.
        """
        pml50 = var.get("pml_50yr_cad", 0.0) / max(sum_insured, 1e-6)
        basis_pen = min(0.15, grid_offset_km / 100.0)   # capped small penalty
        # Weighted risk aggregate; weights sum to 1 on the two core drivers.
        risk = 0.6 * min(1.0, expected_loss_ratio / 0.25) \
             + 0.4 * min(1.0, pml50) \
             + basis_pen
        score = 100.0 * float(np.exp(-1.6 * risk))
        return float(np.clip(score, 0.0, 100.0))


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #

def compute_loss_distribution(
    exposure: AssetExposure,
    db_path: Path = DEFAULT_DB_PATH,
    params: Optional[LossModelParameters] = None,
    data_source: str = "MOCK",
) -> LossDistribution:
    """Functional entry point used by the API service layer."""
    return ProbabilisticLossModel(params).simulate(exposure, db_path, data_source)
