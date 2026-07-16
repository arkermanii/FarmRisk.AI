"""
FarmRisk.AI — Pricing: Actuarial Premium Engine (Phase 3c).

Implements the gross-premium identity from the engine spec

    Gross_Premium = (Expected_Loss x Risk_Factor) + Expenses + Profit_Margin

and returns a fully itemised breakdown for the XAI Transparency Report that must
accompany every quote.

Risk factor
-----------
``Risk_Factor`` is a multiplicative loading (>= 1) on the pure premium that
prices the *uncertainty* around the expected loss, not the mean itself:

    Risk_Factor = 1 + tail_load + basis_load + parameter_load + copula_load

  * ``tail_load``       — severity of the EVT tail: (PML_50yr / SumInsured)
                          relative to the expected loss ratio.
  * ``basis_load``      — residual parametric basis risk for the asset
                          (spatial grid offset + any calibrated basis score).
  * ``parameter_load``  — estimation uncertainty, scaled by the loss coefficient
                          of variation and the length of the calibration record.
  * ``copula_load``     — portfolio-level **tail-dependence** surcharge. When the
                          new risk is highly co-monotone with the existing book
                          (same peril/region), diversification fails exactly when
                          it is needed; an upper-tail-dependence coefficient from
                          a Gumbel copula quantifies and charges for that.

Portfolio tail dependence (copula)
----------------------------------
The Gumbel copula's upper-tail-dependence coefficient is

    lambda_U = 2 - 2^(1/theta),   theta >= 1

which rises from 0 (independence) to 1 (perfect tail comonotonicity). ``theta``
is inferred from a supplied portfolio correlation via Kendall's-tau inversion
(``theta = 1 / (1 - tau)``). This is a lightweight but genuine copula treatment
of the "diversification disappears in the tail" problem the spec calls out.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict, field
from typing import Dict, Optional

import numpy as np

from src.pricing.loss_model import LossDistribution

LOGGER = logging.getLogger("farmrisk.pricing.engine")


# --------------------------------------------------------------------------- #
# Copula — portfolio upper-tail dependence
# --------------------------------------------------------------------------- #

def gumbel_theta_from_tau(kendall_tau: float) -> float:
    """Invert Kendall's tau to the Gumbel copula parameter theta (>= 1).

    For the Gumbel copula, tau = 1 - 1/theta  =>  theta = 1 / (1 - tau).
    """
    tau = float(np.clip(kendall_tau, 0.0, 0.98))
    return 1.0 / (1.0 - tau)


def gumbel_upper_tail_dependence(theta: float) -> float:
    """Upper-tail-dependence coefficient lambda_U = 2 - 2^(1/theta) in [0, 1)."""
    theta = max(1.0, float(theta))
    return float(2.0 - 2.0 ** (1.0 / theta))


@dataclass
class PortfolioContext:
    """Insurer's existing book, used to price tail dependence and concentration."""

    # Rank correlation of this asset's loss with the existing portfolio loss.
    correlation_with_book: float = 0.0
    # Fraction of the book already exposed to the same peril/region [0, 1].
    concentration_fraction: float = 0.0
    # Number of effectively independent risks in the book (diversification depth).
    effective_risks: int = 100


# --------------------------------------------------------------------------- #
# Pricing parameters
# --------------------------------------------------------------------------- #

@dataclass
class PricingParameters:
    """Loadings and expense/margin configuration."""

    expense_ratio: float = 0.15           # of the risk premium
    fixed_policy_fee_cad: float = 250.0    # per-contract admin cost
    min_profit_margin_ratio: float = 0.05  # floor on insurer margin
    # Loading caps keep the risk factor in a defensible commercial band.
    max_risk_factor: float = 2.5
    tail_load_weight: float = 0.8
    basis_load_weight: float = 0.5
    parameter_load_weight: float = 0.3
    copula_load_weight: float = 0.6
    min_rate_on_line: float = 0.005        # premium/sum_insured floor


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #

@dataclass
class PremiumQuote:
    asset_code: str
    coverage_year: int
    sum_insured_cad: float
    expected_loss_cad: float
    risk_factor: float
    risk_premium_cad: float                # expected_loss * risk_factor
    expenses_cad: float
    profit_margin_cad: float
    gross_premium_cad: float
    premium_rate_pct: float                # gross / sum_insured * 100
    loadings: Dict[str, float]             # itemised risk-factor components
    transparency: Dict[str, object]        # full XAI audit block

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("sum_insured_cad", "expected_loss_cad", "risk_premium_cad",
                  "expenses_cad", "profit_margin_cad", "gross_premium_cad"):
            d[k] = round(d[k], 2)
        d["risk_factor"] = round(d["risk_factor"], 4)
        d["premium_rate_pct"] = round(d["premium_rate_pct"], 4)
        return d


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #

class PricingEngine:
    """Compute a gross premium and its transparent breakdown from a loss run."""

    def __init__(self, params: Optional[PricingParameters] = None) -> None:
        self.params = params or PricingParameters()

    def _risk_factor(
        self,
        loss: LossDistribution,
        n_history_years: int,
        basis_risk_score: float,
        portfolio: PortfolioContext,
    ) -> Dict[str, float]:
        """Build the itemised risk factor. Returns the components + the total."""
        p = self.params
        sum_insured = max(loss.sum_insured_cad, 1e-6)

        # Tail load: 1-in-50 PML relative to sum insured, net of the mean already
        # charged in the pure premium.
        pml50_ratio = loss.value_at_risk.get("pml_50yr_cad", 0.0) / sum_insured
        tail_load = p.tail_load_weight * max(0.0, pml50_ratio - loss.expected_loss_ratio)

        # Basis load: spatial + calibrated basis risk (both already in [0, ~0.4]).
        grid_offset_km = float(loss.provenance.get("grid_offset_km", 0.0)) \
            if isinstance(loss.provenance, dict) else 0.0
        basis_load = p.basis_load_weight * (min(0.4, basis_risk_score)
                                            + min(0.2, grid_offset_km / 200.0))

        # Parameter (estimation) load: high CV and short records raise it.
        record_penalty = np.clip(20.0 / max(n_history_years, 1) - 1.0, 0.0, 1.0)
        parameter_load = p.parameter_load_weight * (
            0.5 * min(2.0, loss.loss_cv) / 2.0 + 0.5 * record_penalty
        )

        # Copula load: portfolio upper-tail dependence x concentration.
        theta = gumbel_theta_from_tau(portfolio.correlation_with_book)
        lambda_u = gumbel_upper_tail_dependence(theta)
        # Shallower books (few effective risks) diversify the tail less, so the
        # 1/sqrt(N) diversification term raises the load as N shrinks.
        diversification = 1.0 / np.sqrt(max(portfolio.effective_risks, 1))
        copula_load = p.copula_load_weight * lambda_u * (
            0.5 * portfolio.concentration_fraction + 0.5 * diversification
        )

        risk_factor = 1.0 + tail_load + basis_load + parameter_load + copula_load
        risk_factor = float(np.clip(risk_factor, 1.0, p.max_risk_factor))

        return {
            "tail_load": round(tail_load, 4),
            "basis_load": round(basis_load, 4),
            "parameter_load": round(parameter_load, 4),
            "copula_load": round(copula_load, 4),
            "gumbel_theta": round(theta, 4),
            "upper_tail_dependence_lambda": round(lambda_u, 4),
            "risk_factor_total": risk_factor,
        }

    def price(
        self,
        loss: LossDistribution,
        insurer_margin_ratio: float,
        portfolio: Optional[PortfolioContext] = None,
        basis_risk_score: float = 0.0,
    ) -> PremiumQuote:
        """Return a :class:`PremiumQuote` for a completed loss run."""
        p = self.params
        portfolio = portfolio or PortfolioContext()
        n_hist = int(loss.provenance.get("n_history_years", 10)) \
            if isinstance(loss.provenance, dict) else 10

        components = self._risk_factor(loss, n_hist, basis_risk_score, portfolio)
        risk_factor = components["risk_factor_total"]

        expected_loss = loss.expected_loss_cad
        risk_premium = expected_loss * risk_factor

        expenses = p.expense_ratio * risk_premium + p.fixed_policy_fee_cad
        margin_ratio = max(p.min_profit_margin_ratio, float(insurer_margin_ratio))
        profit_margin = margin_ratio * risk_premium

        gross = risk_premium + expenses + profit_margin

        # Enforce a minimum rate-on-line so trivially small pure premiums still
        # cover fixed costs and capital.
        sum_insured = max(loss.sum_insured_cad, 1e-6)
        min_gross = p.min_rate_on_line * sum_insured
        if gross < min_gross:
            LOGGER.info("Gross premium floored by min rate-on-line (%.2f -> %.2f).",
                        gross, min_gross)
            gross = min_gross

        rate_pct = gross / sum_insured * 100.0

        transparency = {
            "formula": "Gross = (ExpectedLoss * RiskFactor) + Expenses + ProfitMargin",
            "expected_loss_source": "ProbabilisticLossModel (non-stationary Monte Carlo)",
            "risk_factor_components": components,
            "expense_ratio": p.expense_ratio,
            "fixed_policy_fee_cad": p.fixed_policy_fee_cad,
            "insurer_margin_ratio_applied": margin_ratio,
            "portfolio_context": asdict(portfolio),
            "loss_provenance": loss.provenance,
            "tail_return_levels": loss.value_at_risk,
            "resilience_score": loss.resilience_score,
        }

        return PremiumQuote(
            asset_code=loss.asset_code,
            coverage_year=loss.coverage_year,
            sum_insured_cad=loss.sum_insured_cad,
            expected_loss_cad=expected_loss,
            risk_factor=risk_factor,
            risk_premium_cad=risk_premium,
            expenses_cad=expenses,
            profit_margin_cad=profit_margin,
            gross_premium_cad=gross,
            premium_rate_pct=rate_pct,
            loadings=components,
            transparency=transparency,
        )


def price_quote(
    loss: LossDistribution,
    insurer_margin_ratio: float,
    portfolio: Optional[PortfolioContext] = None,
    basis_risk_score: float = 0.0,
    params: Optional[PricingParameters] = None,
) -> PremiumQuote:
    """Functional entry point used by the API service layer."""
    return PricingEngine(params).price(loss, insurer_margin_ratio, portfolio, basis_risk_score)
