"""
FarmRisk.AI — API: Service Layer (framework-free business logic).

This module contains the *actual* logic behind the three endpoints, written in
plain Python (no FastAPI/pydantic import) so it is unit-testable without a web
server and can be reused by batch jobs. ``main.py`` is a thin FastAPI adapter
over these functions.

Flow
----
``score_risk`` (POST /v1/risk-score)
    GeoJSON polygon + crop + planting date
      -> resolve the nearest spatial_unit (the climate panel to price against)
      -> register the asset geometry (centroid, area, spatial basis offset)
      -> run the non-stationary probabilistic loss model
      -> emit a Resilience Score + Probabilistic Loss, and write an immutable
         audit record whose id IS the risk-score id.

``quote`` (POST /v1/quote)
    risk_score_id (+ insurer margin + portfolio context)
      -> re-load the audited risk-score decision (system of record)
      -> run the actuarial pricing engine (premium + transparency)
      -> write a second audit record linked to the risk-score id.

``get_audit`` (GET /v1/audit-log/{id})
    -> return the immutable record + a live chain-integrity check.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.ingestion.schema_migration import (
    apply_migration,
    haversine_km,
    polygon_metrics,
    register_asset,
)
from src.pricing.loss_model import (
    AssetExposure,
    LossModelParameters,
    compute_loss_distribution,
)
from src.pricing.pricing_engine import (
    PortfolioContext,
    PricingParameters,
    price_quote,
)
from src.api.audit import AuditLog, DEFAULT_DB_PATH

LOGGER = logging.getLogger("farmrisk.api.service")


class ServiceError(Exception):
    """Raised for client-correctable failures (mapped to HTTP 4xx in main.py)."""


# --------------------------------------------------------------------------- #
# Spatial unit resolution
# --------------------------------------------------------------------------- #

def resolve_unit(db_path: Path, centroid_lat: float, centroid_lon: float
                 ) -> Tuple[int, str, float]:
    """Return the (unit_id, unit_code, offset_km) of the nearest spatial_unit.

    The county climate/yield panel of the nearest unit is what the loss model
    prices against; the great-circle offset is a first-order spatial basis-risk
    signal that flows into both the resilience score and the premium loading.
    """
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT unit_id, unit_code, centroid_lat, centroid_lon FROM spatial_units"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        raise ServiceError("No spatial_units in database; run the initializer/migration.")

    best = min(
        rows, key=lambda r: haversine_km(centroid_lat, centroid_lon, r[2], r[3])
    )
    offset = haversine_km(centroid_lat, centroid_lon, best[2], best[3])
    return int(best[0]), str(best[1]), float(offset)


# --------------------------------------------------------------------------- #
# Endpoint 1 — risk score
# --------------------------------------------------------------------------- #

@dataclass
class RiskScoreResult:
    risk_score_id: str
    asset_code: str
    unit_id: int
    unit_code: str
    crop_id: str
    coverage_year: int
    centroid_lat: float
    centroid_lon: float
    area_ha: float
    grid_offset_km: float
    resilience_score: float
    probabilistic_loss: dict
    transparency_ref: str


def score_risk(
    geometry: dict,
    crop_id: str,
    planting_date: Optional[str],
    coverage_year: int,
    asset_code: Optional[str] = None,
    sum_insured_cad: Optional[float] = None,
    db_path: Path = DEFAULT_DB_PATH,
    data_source: str = "MOCK",
    loss_params: Optional[LossModelParameters] = None,
) -> RiskScoreResult:
    """Handler behind POST /v1/risk-score."""
    if geometry is None or geometry.get("type") not in ("Polygon", "MultiPolygon"):
        raise ServiceError("geometry must be a GeoJSON Polygon or MultiPolygon.")

    # Ensure the geospatial tables exist (idempotent) before registering.
    apply_migration(db_path=db_path, seed=True)

    centroid_lon, centroid_lat, area_ha = polygon_metrics(geometry)
    unit_id, unit_code, _ = resolve_unit(db_path, centroid_lat, centroid_lon)

    code = asset_code or f"ASSET-{unit_code}-{coverage_year}-{abs(hash((round(centroid_lat,4), round(centroid_lon,4)))) % 100000:05d}"
    reg = register_asset(
        db_path=db_path, asset_code=code, unit_id=unit_id, crop_id=crop_id,
        geometry=geometry, planting_date=planting_date, data_source="API",
    )

    exposure = AssetExposure(
        asset_code=code,
        unit_id=unit_id,
        crop_id=crop_id,
        area_ha=reg["area_ha"],
        coverage_year=coverage_year,
        sum_insured_cad=sum_insured_cad,
        grid_offset_km=reg["grid_offset_km"],
    )
    loss = compute_loss_distribution(
        exposure, db_path=db_path, params=loss_params, data_source=data_source
    )

    probabilistic_loss = {
        "expected_loss_cad": round(loss.expected_loss_cad, 2),
        "expected_loss_ratio": round(loss.expected_loss_ratio, 6),
        "prob_of_loss": loss.prob_of_loss,
        "sum_insured_cad": round(loss.sum_insured_cad, 2),
        "value_at_risk": loss.value_at_risk,
        "gpd_tail": loss.gpd_tail,
    }

    audit = AuditLog(db_path)
    record = audit.write_record(
        endpoint="POST /v1/risk-score",
        request={
            "geometry_type": geometry.get("type"),
            "crop_id": crop_id,
            "planting_date": planting_date,
            "coverage_year": coverage_year,
            "resolved_unit_id": unit_id,
            "resolved_unit_code": unit_code,
        },
        response={
            "asset_code": code,
            "resilience_score": loss.resilience_score,
            "probabilistic_loss": probabilistic_loss,
            "area_ha": reg["area_ha"],
            "grid_offset_km": reg["grid_offset_km"],
        },
        logic=dict(loss.provenance),
        subject_ref=code,
    )

    return RiskScoreResult(
        risk_score_id=record.audit_id,
        asset_code=code,
        unit_id=unit_id,
        unit_code=unit_code,
        crop_id=crop_id,
        coverage_year=coverage_year,
        centroid_lat=reg["centroid_lat"],
        centroid_lon=reg["centroid_lon"],
        area_ha=reg["area_ha"],
        grid_offset_km=reg["grid_offset_km"],
        resilience_score=loss.resilience_score,
        probabilistic_loss=probabilistic_loss,
        transparency_ref=record.audit_id,
    )


# --------------------------------------------------------------------------- #
# Endpoint 2 — quote
# --------------------------------------------------------------------------- #

@dataclass
class QuoteResult:
    quote_id: str
    risk_score_id: str
    asset_code: str
    coverage_year: int
    sum_insured_cad: float
    expected_loss_cad: float
    risk_factor: float
    gross_premium_cad: float
    premium_rate_pct: float
    breakdown: dict
    transparency: dict
    audit_log_id: str


def quote(
    risk_score_id: str,
    insurer_margin_ratio: float,
    portfolio_context: Optional[dict] = None,
    basis_risk_score: float = 0.0,
    db_path: Path = DEFAULT_DB_PATH,
    data_source: str = "MOCK",
    pricing_params: Optional[PricingParameters] = None,
    loss_params: Optional[LossModelParameters] = None,
) -> QuoteResult:
    """Handler behind POST /v1/quote.

    Re-derives the loss distribution from the audited risk-score decision (rather
    than trusting a client-passed number), prices it, and links the two audit
    records so the full chain from polygon to premium is reproducible.
    """
    audit = AuditLog(db_path)
    rs = audit.get_record(risk_score_id)
    if rs is None or rs.endpoint != "POST /v1/risk-score":
        raise ServiceError(f"risk_score_id {risk_score_id!r} not found or not a risk score.")

    asset_code = rs.subject_ref
    resp = rs.response
    unit_id = rs.request["resolved_unit_id"]
    crop_id = rs.request["crop_id"]
    coverage_year = rs.request["coverage_year"]
    sum_insured = resp["probabilistic_loss"]["sum_insured_cad"]

    exposure = AssetExposure(
        asset_code=asset_code, unit_id=unit_id, crop_id=crop_id,
        area_ha=resp["area_ha"], coverage_year=coverage_year,
        sum_insured_cad=sum_insured, grid_offset_km=resp["grid_offset_km"],
    )
    loss = compute_loss_distribution(
        exposure, db_path=db_path, params=loss_params, data_source=data_source
    )

    pc = PortfolioContext(**portfolio_context) if portfolio_context else PortfolioContext()
    premium = price_quote(
        loss, insurer_margin_ratio=insurer_margin_ratio, portfolio=pc,
        basis_risk_score=basis_risk_score, params=pricing_params,
    )

    breakdown = {
        "expected_loss_cad": round(premium.expected_loss_cad, 2),
        "risk_factor": round(premium.risk_factor, 4),
        "risk_premium_cad": round(premium.risk_premium_cad, 2),
        "expenses_cad": round(premium.expenses_cad, 2),
        "profit_margin_cad": round(premium.profit_margin_cad, 2),
        "gross_premium_cad": round(premium.gross_premium_cad, 2),
        "loadings": premium.loadings,
    }

    record = audit.write_record(
        endpoint="POST /v1/quote",
        request={
            "risk_score_id": risk_score_id,
            "insurer_margin_ratio": insurer_margin_ratio,
            "portfolio_context": portfolio_context or {},
            "basis_risk_score": basis_risk_score,
        },
        response=breakdown,
        logic=dict(premium.transparency),
        subject_ref=asset_code,
    )

    return QuoteResult(
        quote_id=record.audit_id,
        risk_score_id=risk_score_id,
        asset_code=asset_code,
        coverage_year=coverage_year,
        sum_insured_cad=premium.sum_insured_cad,
        expected_loss_cad=premium.expected_loss_cad,
        risk_factor=premium.risk_factor,
        gross_premium_cad=premium.gross_premium_cad,
        premium_rate_pct=premium.premium_rate_pct,
        breakdown=breakdown,
        transparency=premium.transparency,
        audit_log_id=record.audit_id,
    )


# --------------------------------------------------------------------------- #
# Endpoint 3 — audit-log retrieval
# --------------------------------------------------------------------------- #

def get_audit(audit_id: str, db_path: Path = DEFAULT_DB_PATH) -> dict:
    """Handler behind GET /v1/audit-log/{id}. Includes a live integrity check."""
    audit = AuditLog(db_path)
    record = audit.get_record(audit_id)
    if record is None:
        raise ServiceError(f"audit_id {audit_id!r} not found.")
    integrity = audit.verify_chain()
    out = record.to_dict()
    out["chain_integrity"] = integrity
    return out
