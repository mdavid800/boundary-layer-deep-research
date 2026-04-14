"""Persist and retrieve research reports from Supabase (Postgres)."""

from __future__ import annotations

import json
import logging

import psycopg2
import psycopg2.extras

from boundary_layer_research.schema import (
    DeepResearchIssue,
    DeepResearchRecentDevelopment,
    FieldSourceEntry,
    ModelInfo,
    ResearchEvidence,
    VerifiedWindFarmFields,
    WindFarmResearchReport,
    normalize_evidence,
)
from boundary_layer_research.seed import _connect

logger = logging.getLogger(__name__)


def _serialize_field_sources(fs: dict) -> dict:
    """Convert field_sources dict to JSON-serializable format."""
    out = {}
    for name, entry in fs.items():
        out[name] = {
            "sources": entry.sources if hasattr(entry, "sources") else [],
            "matches_windfarm_db": entry.matches_windfarm_db if hasattr(entry, "matches_windfarm_db") else None,
            "matches_turbine_db": entry.matches_turbine_db if hasattr(entry, "matches_turbine_db") else None,
        }
    return out


def _serialize_evidence(evidence: ResearchEvidence) -> dict:
    """Convert report evidence to a JSON-serializable dict."""
    return {
        "trace_path": evidence.trace_path,
        "trace_created_at": evidence.trace_created_at,
        "tool_call_count": evidence.tool_call_count,
        "fetched_urls": evidence.fetched_urls,
    }


def save_report(report: WindFarmResearchReport) -> None:
    """Upsert a research report into windfarm_research_reports."""
    vf = report.verified_fields
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO public.windfarm_research_reports (
                    wind_farm_id,
                    classification,
                    confidence,
                    verification_summary,
                    verified_status,
                    verified_stakeholders,
                    verified_capacity_mw,
                    verified_mec_mw,
                    verified_n_turbines,
                    verified_turbine_model,
                    verified_turbine_oem,
                    verified_turbine_rated_power_mw,
                    verified_turbine_rotor_diameter_m,
                    verified_hub_height_m,
                    verified_foundation_type,
                    verified_fully_commissioned_date,
                    field_sources,
                    issues,
                    recent_developments,
                    source_urls,
                    evidence,
                    model_provider,
                    model_name,
                    generated_at
                ) VALUES (
                    %(wind_farm_id)s,
                    %(classification)s,
                    %(confidence)s,
                    %(verification_summary)s,
                    %(verified_status)s,
                    %(verified_stakeholders)s,
                    %(verified_capacity_mw)s,
                    %(verified_mec_mw)s,
                    %(verified_n_turbines)s,
                    %(verified_turbine_model)s,
                    %(verified_turbine_oem)s,
                    %(verified_turbine_rated_power_mw)s,
                    %(verified_turbine_rotor_diameter_m)s,
                    %(verified_hub_height_m)s,
                    %(verified_foundation_type)s,
                    %(verified_fully_commissioned_date)s,
                    %(field_sources)s,
                    %(issues)s,
                    %(recent_developments)s,
                    %(source_urls)s,
                    %(evidence)s,
                    %(model_provider)s,
                    %(model_name)s,
                    %(generated_at)s
                )
                ON CONFLICT (wind_farm_id) DO UPDATE SET
                    classification = EXCLUDED.classification,
                    confidence = EXCLUDED.confidence,
                    verification_summary = EXCLUDED.verification_summary,
                    verified_status = EXCLUDED.verified_status,
                    verified_stakeholders = EXCLUDED.verified_stakeholders,
                    verified_capacity_mw = EXCLUDED.verified_capacity_mw,
                    verified_mec_mw = EXCLUDED.verified_mec_mw,
                    verified_n_turbines = EXCLUDED.verified_n_turbines,
                    verified_turbine_model = EXCLUDED.verified_turbine_model,
                    verified_turbine_oem = EXCLUDED.verified_turbine_oem,
                    verified_turbine_rated_power_mw = EXCLUDED.verified_turbine_rated_power_mw,
                    verified_turbine_rotor_diameter_m = EXCLUDED.verified_turbine_rotor_diameter_m,
                    verified_hub_height_m = EXCLUDED.verified_hub_height_m,
                    verified_foundation_type = EXCLUDED.verified_foundation_type,
                    verified_fully_commissioned_date = EXCLUDED.verified_fully_commissioned_date,
                    field_sources = EXCLUDED.field_sources,
                    issues = EXCLUDED.issues,
                    recent_developments = EXCLUDED.recent_developments,
                    source_urls = EXCLUDED.source_urls,
                    evidence = EXCLUDED.evidence,
                    model_provider = EXCLUDED.model_provider,
                    model_name = EXCLUDED.model_name,
                    generated_at = EXCLUDED.generated_at
                """,
                {
                    "wind_farm_id": int(report.wind_farm_id),
                    "classification": report.classification,
                    "confidence": report.confidence,
                    "verification_summary": report.verification_summary,
                    "verified_status": vf.status,
                    "verified_stakeholders": vf.stakeholders or [],
                    "verified_capacity_mw": vf.capacity_mw,
                    "verified_mec_mw": vf.mec_mw,
                    "verified_n_turbines": vf.n_turbines,
                    "verified_turbine_model": vf.turbine_model,
                    "verified_turbine_oem": vf.turbine_oem,
                    "verified_turbine_rated_power_mw": vf.turbine_rated_power_mw,
                    "verified_turbine_rotor_diameter_m": vf.turbine_rotor_diameter_m,
                    "verified_hub_height_m": vf.hub_height_m,
                    "verified_foundation_type": vf.foundation_type,
                    "verified_fully_commissioned_date": vf.fully_commissioned_date,
                    "field_sources": json.dumps(_serialize_field_sources(report.field_sources)),
                    "issues": json.dumps([{"code": i.code, "field": i.field, "description": i.description} for i in report.issues]),
                    "recent_developments": json.dumps([{"title": d.title, "date": d.date, "summary": d.summary, "source_url": d.source_url} for d in report.recent_developments]),
                    "source_urls": report.source_urls,
                    "evidence": json.dumps(_serialize_evidence(report.evidence)),
                    "model_provider": report.model.provider,
                    "model_name": report.model.name,
                    "generated_at": report.generated_at,
                },
            )
        conn.commit()
    finally:
        conn.close()


def get_report(wind_farm_id: int | str) -> WindFarmResearchReport | None:
    """Retrieve a cached research report for a wind farm."""
    conn = _connect()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT *
                FROM public.windfarm_research_reports
                WHERE wind_farm_id = %s
                LIMIT 1
                """,
                (int(wind_farm_id),),
            )
            row = cur.fetchone()
            if not row:
                return None

            issues_raw = row["issues"] if isinstance(row["issues"], list) else json.loads(row["issues"] or "[]")
            devs_raw = row["recent_developments"] if isinstance(row["recent_developments"], list) else json.loads(row["recent_developments"] or "[]")
            fs_raw = row.get("field_sources")
            if isinstance(fs_raw, str):
                fs_raw = json.loads(fs_raw or "{}")
            elif not isinstance(fs_raw, dict):
                fs_raw = {}
            evidence_raw = row.get("evidence")
            if isinstance(evidence_raw, str):
                evidence_raw = json.loads(evidence_raw or "{}")
            elif not isinstance(evidence_raw, dict):
                evidence_raw = {}

            return WindFarmResearchReport(
                wind_farm_id=str(row["wind_farm_id"]),
                classification=row["classification"],
                confidence=row["confidence"],
                verification_summary=row["verification_summary"],
                verified_fields=VerifiedWindFarmFields(
                    status=row.get("verified_status"),
                    stakeholders=row.get("verified_stakeholders") or [],
                    capacity_mw=_to_float(row.get("verified_capacity_mw")),
                    mec_mw=_to_float(row.get("verified_mec_mw")),
                    n_turbines=_to_int(row.get("verified_n_turbines")),
                    turbine_model=row.get("verified_turbine_model"),
                    turbine_oem=row.get("verified_turbine_oem"),
                    turbine_rated_power_mw=_to_float(row.get("verified_turbine_rated_power_mw")),
                    turbine_rotor_diameter_m=_to_float(row.get("verified_turbine_rotor_diameter_m")),
                    hub_height_m=_to_float(row.get("verified_hub_height_m")),
                    foundation_type=row.get("verified_foundation_type"),
                    fully_commissioned_date=row.get("verified_fully_commissioned_date"),
                ),
                field_sources={
                    k: FieldSourceEntry(
                        sources=v.get("sources", []),
                        matches_windfarm_db=v.get("matches_windfarm_db"),
                        matches_turbine_db=v.get("matches_turbine_db"),
                    )
                    for k, v in fs_raw.items()
                    if isinstance(v, dict)
                },
                issues=[
                    DeepResearchIssue(code=i.get("code", ""), field=i.get("field", ""), description=i.get("description", ""))
                    for i in issues_raw
                ],
                recent_developments=[
                    DeepResearchRecentDevelopment(
                        title=d.get("title", ""),
                        date=d.get("date"),
                        summary=d.get("summary", ""),
                        source_url=d.get("source_url", ""),
                    )
                    for d in devs_raw
                ],
                source_urls=row.get("source_urls") or [],
                evidence=normalize_evidence(evidence_raw),
                generated_at=str(row.get("generated_at", "")),
                model=ModelInfo(
                    provider=row.get("model_provider", "trajectorykit"),
                    name=row.get("model_name", "unknown"),
                ),
            )
    finally:
        conn.close()


def _to_float(v: object) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _to_int(v: object) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
