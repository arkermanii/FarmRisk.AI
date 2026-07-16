"""
FarmRisk.AI — API: XAI Transparency Report Generator.

Every risk score and premium quote must ship with a "Transparency Report" that
documents the inputs and the decision logic (engine spec, section 1). This module
turns the immutable audit record of a quote — together with the model-calibration
and basis-risk evidence — into a client-facing PDF a carrier's actuary or
regulator can audit.

Two layers, so the content is testable without reportlab:
  * ``build_transparency_content(...)`` — pure-Python assembly of the structured
    report from an audit record + calibration + claims evidence. No PDF import.
  * ``render_transparency_pdf(content, out_path)`` — reportlab Platypus renderer
    (imported lazily; only needed when actually producing a file).

``generate_report_for_quote(...)`` wires them together against ``farmrisk.db``.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.api.audit import AuditLog
from src.pricing.calibration import fit_index, CalibrationResult

LOGGER = logging.getLogger("farmrisk.api.transparency")

BRAND = "FarmRisk.AI"


# --------------------------------------------------------------------------- #
# Content assembly (pure Python)
# --------------------------------------------------------------------------- #

def _fmt_cad(x: float) -> str:
    return f"${x:,.2f}"


def build_transparency_content(
    quote_record: Dict[str, Any],
    risk_score_record: Optional[Dict[str, Any]],
    calibration: Optional[CalibrationResult],
    claims_stats: Optional[Dict[str, float]],
    chain_integrity: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the structured Transparency Report from audited decision records.

    ``quote_record`` and ``risk_score_record`` are the ``.to_dict()`` forms of the
    audit records for the quote and its parent risk score.
    """
    resp = quote_record["response"]
    logic = quote_record["logic"]
    rf = logic.get("risk_factor_components", {})
    loss_prov = logic.get("loss_provenance", {})
    tail = logic.get("tail_return_levels", {})

    asset_code = quote_record.get("subject_ref", "n/a")
    rs_resp = (risk_score_record or {}).get("response", {})
    rs_req = (risk_score_record or {}).get("request", {})
    prob_loss = rs_resp.get("probabilistic_loss", {})

    summary = {
        "asset_code": asset_code,
        "coverage_year": (risk_score_record or {}).get("request", {}).get("coverage_year"),
        "crop_id": rs_req.get("crop_id"),
        "resolved_unit": rs_req.get("resolved_unit_code"),
        "resilience_score": logic.get("resilience_score", rs_resp.get("resilience_score")),
        "gross_premium_cad": resp.get("gross_premium_cad"),
        "premium_rate_pct": None,  # filled from breakdown below if present
        "sum_insured_cad": resp.get("gross_premium_cad") and prob_loss.get("sum_insured_cad"),
        "expected_loss_cad": resp.get("expected_loss_cad"),
    }

    premium_breakdown = [
        ("Expected loss (pure premium)", resp.get("expected_loss_cad")),
        ("x Risk factor", resp.get("risk_factor")),
        ("= Risk premium", resp.get("risk_premium_cad")),
        ("+ Expenses", resp.get("expenses_cad")),
        ("+ Profit margin", resp.get("profit_margin_cad")),
        ("= Gross premium", resp.get("gross_premium_cad")),
    ]

    risk_factor_rows = [
        ("Tail load (EVT severity)", rf.get("tail_load")),
        ("Basis load (spatial/index)", rf.get("basis_load")),
        ("Parameter load (estimation)", rf.get("parameter_load")),
        ("Copula load (portfolio tail dependence)", rf.get("copula_load")),
        ("Gumbel theta", rf.get("gumbel_theta")),
        ("Upper-tail dependence lambda", rf.get("upper_tail_dependence_lambda")),
        ("Total risk factor", rf.get("risk_factor_total")),
    ]

    tail_rows = [(k.replace("_", " "), v) for k, v in sorted(tail.items())]

    calibration_block = None
    if calibration is not None:
        calibration_block = {
            "yield_source": calibration.yield_source,
            "climate_source": calibration.climate_source,
            "n_records": calibration.n_records,
            "r2_detrended": calibration.r2_detrended,
            "r2_raw": calibration.r2_raw,
            "r2_target": calibration.r2_target,
            "meets_target": calibration.meets_r2_target,
            "coefficients": calibration.coefficients,
            "tech_slope": calibration.tech_slope_t_ha_per_year,
        }

    integrity = chain_integrity or quote_record.get("chain_integrity", {})

    return {
        "brand": BRAND,
        "title": "Risk & Premium Transparency Report",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quote_id": quote_record.get("audit_id"),
        "risk_score_id": (risk_score_record or {}).get("audit_id"),
        "summary": summary,
        "premium_formula": logic.get(
            "formula", "Gross = (ExpectedLoss x RiskFactor) + Expenses + ProfitMargin"),
        "premium_breakdown": premium_breakdown,
        "risk_factor_rows": risk_factor_rows,
        "probabilistic_loss": prob_loss,
        "tail_rows": tail_rows,
        "loss_provenance": loss_prov,
        "calibration": calibration_block,
        "claims_stats": claims_stats or {},
        "chain_integrity": integrity,
        "quote_hash": quote_record.get("record_hash"),
        "explainability_note": loss_prov.get("explainability", ""),
    }


# --------------------------------------------------------------------------- #
# PDF rendering (reportlab, lazy import)
# --------------------------------------------------------------------------- #

def render_transparency_pdf(content: Dict[str, Any], out_path: Path) -> Path:
    """Render the assembled content to a client-facing PDF. Returns the path."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0B3D5C")
    accent = colors.HexColor("#1C7C54")
    grey = colors.HexColor("#555555")

    styles.add(ParagraphStyle("BrandTitle", parent=styles["Title"], textColor=navy,
                              fontSize=20, spaceAfter=2))
    styles.add(ParagraphStyle("Sub", parent=styles["Normal"], textColor=grey, fontSize=9))
    styles.add(ParagraphStyle("H2", parent=styles["Heading2"], textColor=navy,
                              fontSize=12, spaceBefore=12, spaceAfter=4))
    styles.add(ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13))
    styles.add(ParagraphStyle("Small", parent=styles["Normal"], fontSize=8, textColor=grey))

    story: List[Any] = []

    def h2(text: str) -> None:
        story.append(Paragraph(text, styles["H2"]))

    def kv_table(rows, col0=3.3, col1=2.9, money=False, highlight_last=False):
        data = []
        for label, val in rows:
            if val is None:
                sval = "-"
            elif money and isinstance(val, (int, float)):
                sval = _fmt_cad(val)
            elif isinstance(val, float):
                sval = f"{val:,.4f}"
            else:
                sval = str(val)
            data.append([Paragraph(str(label), styles["Body"]),
                        Paragraph(sval, styles["Body"])])
        t = Table(data, colWidths=[col0 * inch, col1 * inch])
        ts = [
            ("LINEBELOW", (0, 0), (-1, -2), 0.3, colors.HexColor("#DDDDDD")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        if highlight_last:
            ts += [("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#EAF3EE")),
                   ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                   ("TEXTCOLOR", (0, -1), (-1, -1), accent)]
        t.setStyle(TableStyle(ts))
        story.append(t)

    # --- header ---
    story.append(Paragraph(content["brand"], styles["BrandTitle"]))
    story.append(Paragraph(content["title"], styles["Sub"]))
    story.append(Paragraph(
        f"Generated {content['generated_utc']} &nbsp;|&nbsp; "
        f"Quote ID {content['quote_id']}", styles["Sub"]))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.2, color=navy))
    story.append(Spacer(1, 8))

    # --- 1. decision summary ---
    s = content["summary"]
    h2("1. Decision Summary")
    kv_table([
        ("Asset", s.get("asset_code")),
        ("Crop / Coverage year", f"{s.get('crop_id')} / {s.get('coverage_year')}"),
        ("Rated against unit", s.get("resolved_unit")),
        ("Resilience score (0-100)", s.get("resilience_score")),
        ("Sum insured", s.get("sum_insured_cad")),
        ("Expected loss (pure premium)", s.get("expected_loss_cad")),
        ("Gross premium", content["premium_breakdown"][-1][1]),
    ], money=False)

    # --- 2. premium build-up ---
    h2("2. Premium Build-Up")
    story.append(Paragraph(content["premium_formula"], styles["Small"]))
    story.append(Spacer(1, 3))
    kv_table(content["premium_breakdown"], money=True, highlight_last=True)

    # --- 3. risk-factor decomposition ---
    h2("3. Risk-Factor Decomposition")
    story.append(Paragraph(
        "The risk factor loads the pure premium for uncertainty. The copula load "
        "prices portfolio upper-tail dependence (Gumbel), i.e. the failure of "
        "diversification precisely in the tail.", styles["Body"]))
    story.append(Spacer(1, 3))
    kv_table(content["risk_factor_rows"], highlight_last=True)

    # --- 4. probabilistic loss & EVT tail ---
    h2("4. Probabilistic Loss & Tail (EVT)")
    pl = content["probabilistic_loss"]
    kv_table([
        ("Probability of loss", pl.get("prob_of_loss")),
        ("Expected loss ratio", pl.get("expected_loss_ratio")),
    ])
    if content["tail_rows"]:
        story.append(Spacer(1, 4))
        story.append(Paragraph("Return-period probable maximum loss:", styles["Body"]))
        kv_table(content["tail_rows"], money=True)

    # --- 5. calibration & basis risk ---
    h2("5. Model Calibration & Basis Risk")
    cal = content["calibration"]
    if cal:
        target_txt = "MEETS" if cal["meets_target"] else "BELOW"
        story.append(Paragraph(
            f"Index calibrated on {cal['yield_source']} yields x {cal['climate_source']} "
            f"climate ({cal['n_records']} records). Detrended "
            f"R<super>2</super> = {cal['r2_detrended']} vs target {cal['r2_target']} "
            f"({target_txt} target). Basis risk is measured as "
            f"|Y_actual - Y_index|.", styles["Body"]))
        story.append(Spacer(1, 3))
        coef_rows = [(k, v) for k, v in cal["coefficients"].items()]
        kv_table(coef_rows)
    cs = content["claims_stats"]
    if cs:
        story.append(Spacer(1, 4))
        kv_table([
            ("Mean |basis error| (t/ha)", cs.get("mean_basis_error_t_ha")),
            ("90th-pctile |basis error| (t/ha)", cs.get("p90_basis_error_t_ha")),
            ("Mean payout-vs-loss gap (CAD/ha)", cs.get("payout_vs_loss_gap_per_ha_cad")),
        ])

    # --- 6. audit & integrity ---
    h2("6. Audit & Immutability")
    ci = content["chain_integrity"] or {}
    kv_table([
        ("Risk-score record", content.get("risk_score_id")),
        ("Quote record", content.get("quote_id")),
        ("Record hash (SHA-256)", (content.get("quote_hash") or "")[:32] + "..."),
        ("Audit chain valid", ci.get("valid")),
        ("Records in chain", ci.get("n_records")),
    ])
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "This report is generated from an append-only, SHA-256 hash-chained audit "
        "log. Any retroactive edit to a historical decision breaks the chain and "
        "is detected on verification. All models assume climate non-stationarity: "
        "baselines are forward-projected, not held to a historical mean.",
        styles["Small"]))

    if content.get("explainability_note"):
        story.append(Spacer(1, 4))
        story.append(Paragraph("Methodology: " + content["explainability_note"],
                              styles["Small"]))

    doc = SimpleDocTemplate(
        str(out_path), pagesize=letter,
        leftMargin=0.8 * inch, rightMargin=0.8 * inch,
        topMargin=0.7 * inch, bottomMargin=0.7 * inch,
        title=f"{content['brand']} Transparency Report {content['quote_id']}",
    )
    doc.build(story)
    LOGGER.info("Transparency PDF written: %s", out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def generate_report_for_quote(
    db_path: Path,
    quote_id: str,
    out_path: Path,
    crop_id: str = "winter_wheat",
    yield_source: str = "OMAFRA",
    climate_source: str = "ERA5-Land",
    claims_stats: Optional[Dict[str, float]] = None,
) -> Path:
    """Load a quote's audit record, gather calibration/basis-risk evidence, render."""
    audit = AuditLog(db_path)
    q = audit.get_record(quote_id)
    if q is None or q.endpoint != "POST /v1/quote":
        raise ValueError(f"quote_id {quote_id!r} not found or not a quote record.")
    rs_id = q.request.get("risk_score_id")
    rs = audit.get_record(rs_id) if rs_id else None

    try:
        calibration, _ = fit_index(
            db_path=db_path, crop_id=crop_id,
            yield_source=yield_source, climate_source=climate_source,
        )
    except Exception as exc:  # calibration is evidence, not a hard dependency
        LOGGER.warning("Calibration unavailable for report: %s", exc)
        calibration = None

    content = build_transparency_content(
        quote_record=q.to_dict(),
        risk_score_record=rs.to_dict() if rs else None,
        calibration=calibration,
        claims_stats=claims_stats,
        chain_integrity=audit.verify_chain(),
    )
    return render_transparency_pdf(content, out_path)
