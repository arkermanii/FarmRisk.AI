"""
FarmRisk.AI — API: Request/Response Schemas (pydantic).

These models define the wire contract for the microservice and are the only
place pydantic is imported. They validate the GeoJSON polygon, crop id, planting
date, margins and portfolio context before anything reaches the service layer.

pydantic v2 is assumed (``model_config`` / ``field_validator``); the models are
written to remain importable under v1 by degrading validators gracefully.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

try:  # pydantic v2
    from pydantic import field_validator
    _V2 = True
except Exception:  # pragma: no cover - pydantic v1 fallback
    from pydantic import validator as field_validator  # type: ignore
    _V2 = False


# --------------------------------------------------------------------------- #
# Shared
# --------------------------------------------------------------------------- #

class GeoJSONGeometry(BaseModel):
    """A GeoJSON Polygon or MultiPolygon geometry."""
    type: str = Field(..., examples=["Polygon"])
    coordinates: List[Any] = Field(..., description="GeoJSON coordinate array.")

    @field_validator("type")
    @classmethod
    def _check_type(cls, v: str) -> str:
        if v not in ("Polygon", "MultiPolygon"):
            raise ValueError("geometry.type must be 'Polygon' or 'MultiPolygon'.")
        return v

    def as_dict(self) -> Dict[str, Any]:
        return {"type": self.type, "coordinates": self.coordinates}


# --------------------------------------------------------------------------- #
# /v1/risk-score
# --------------------------------------------------------------------------- #

class RiskScoreRequest(BaseModel):
    geometry: GeoJSONGeometry
    crop_id: str = Field(..., examples=["winter_wheat"])
    planting_date: Optional[date] = Field(None, examples=["2025-10-05"])
    coverage_year: int = Field(..., ge=1990, le=2100, examples=[2026])
    asset_code: Optional[str] = Field(None, description="Client asset id (optional).")
    sum_insured_cad: Optional[float] = Field(
        None, gt=0, description="Override sum insured; else derived from revenue."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-81.60, 43.68], [-81.58, 43.68],
                        [-81.58, 43.70], [-81.60, 43.70], [-81.60, 43.68],
                    ]],
                },
                "crop_id": "winter_wheat",
                "planting_date": "2025-10-05",
                "coverage_year": 2026,
                "asset_code": "ON-HUR-FARM-001",
            }
        }
    }


class ProbabilisticLoss(BaseModel):
    expected_loss_cad: float
    expected_loss_ratio: float
    prob_of_loss: float
    sum_insured_cad: float
    value_at_risk: Dict[str, float]
    gpd_tail: Optional[Dict[str, Any]] = None


class RiskScoreResponse(BaseModel):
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
    resilience_score: float = Field(..., ge=0, le=100)
    probabilistic_loss: ProbabilisticLoss
    transparency_ref: str


# --------------------------------------------------------------------------- #
# /v1/quote
# --------------------------------------------------------------------------- #

class PortfolioContextModel(BaseModel):
    correlation_with_book: float = Field(0.0, ge=-1.0, le=1.0)
    concentration_fraction: float = Field(0.0, ge=0.0, le=1.0)
    effective_risks: int = Field(100, ge=1)


class QuoteRequest(BaseModel):
    risk_score_id: str = Field(..., description="Id returned by /v1/risk-score.")
    insurer_margin_ratio: float = Field(..., ge=0.0, le=1.0, examples=[0.10])
    portfolio_context: Optional[PortfolioContextModel] = None
    basis_risk_score: float = Field(0.0, ge=0.0, le=1.0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "risk_score_id": "b1f2c3d4e5f60718293a4b5c6d7e8f90",
                "insurer_margin_ratio": 0.12,
                "portfolio_context": {
                    "correlation_with_book": 0.5,
                    "concentration_fraction": 0.4,
                    "effective_risks": 20,
                },
                "basis_risk_score": 0.18,
            }
        }
    }


class QuoteResponse(BaseModel):
    quote_id: str
    risk_score_id: str
    asset_code: str
    coverage_year: int
    sum_insured_cad: float
    expected_loss_cad: float
    risk_factor: float
    gross_premium_cad: float
    premium_rate_pct: float
    breakdown: Dict[str, Any]
    transparency: Dict[str, Any]
    audit_log_id: str


# --------------------------------------------------------------------------- #
# /v1/audit-log/{id}
# --------------------------------------------------------------------------- #

class AuditLogResponse(BaseModel):
    audit_id: str
    seq: int
    created_utc: str
    endpoint: str
    subject_ref: Optional[str] = None
    request: Dict[str, Any]
    response: Dict[str, Any]
    logic: Dict[str, Any]
    prev_hash: str
    record_hash: str
    chain_integrity: Dict[str, Any]
