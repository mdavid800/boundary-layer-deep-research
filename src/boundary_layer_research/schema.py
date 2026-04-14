"""Output schema, types, and validation for wind farm research reports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Literal

# ---------------------------------------------------------------------------
# Enums / literal types
# ---------------------------------------------------------------------------

RESEARCH_STATUSES = (
    "Fully Commissioned",
    "Under Construction",
    "Pre-Construction",
    "Consent Authorised",
    "Consent Application Submitted",
    "Development Zone / lease area",
    "Concept",
)

ResearchStatus = Literal[
    "Fully Commissioned",
    "Under Construction",
    "Pre-Construction",
    "Consent Authorised",
    "Consent Application Submitted",
    "Development Zone / lease area",
    "Concept",
]

ResearchClassification = Literal[
    "offshore_wind",
    "tidal",
    "development_zone",
    "other",
]

ConfidenceBand = Literal["low", "medium", "high"]

IssueCode = Literal[
    "non_offshore_wind_asset",
    "value_mismatch",
    "missing_value",
    "low_confidence",
    "source_not_accessible",
]

VALID_CLASSIFICATIONS: set[str] = {"offshore_wind", "tidal", "development_zone", "other"}
VALID_CONFIDENCES: set[str] = {"low", "medium", "high"}
VALID_ISSUE_CODES: set[str] = {
    "non_offshore_wind_asset",
    "value_mismatch",
    "missing_value",
    "low_confidence",
    "source_not_accessible",
}

# All field names in VerifiedWindFarmFields
VERIFIED_FIELD_NAMES: set[str] = {
    "status",
    "stakeholders",
    "capacity_mw",
    "mec_mw",
    "n_turbines",
    "turbine_model",
    "turbine_oem",
    "turbine_rated_power_mw",
    "turbine_rotor_diameter_m",
    "hub_height_m",
    "foundation_type",
    "fully_commissioned_date",
}

VALID_ISSUE_FIELDS: set[str] = VERIFIED_FIELD_NAMES | {"classification", "recent_developments"}

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class VerifiedWindFarmFields:
    status: str | None = None
    stakeholders: list[str] = field(default_factory=list)
    capacity_mw: float | None = None
    mec_mw: float | None = None
    n_turbines: int | None = None
    turbine_model: str | None = None
    turbine_oem: str | None = None
    turbine_rated_power_mw: float | None = None
    turbine_rotor_diameter_m: float | None = None
    hub_height_m: float | None = None
    foundation_type: str | None = None
    fully_commissioned_date: str | None = None


@dataclass
class DeepResearchIssue:
    code: str
    field: str
    description: str


@dataclass
class DeepResearchRecentDevelopment:
    title: str
    date: str | None
    summary: str
    source_url: str


@dataclass
class ModelInfo:
    provider: str = "trajectorykit"
    name: str = "trajectorykit-local"


@dataclass
class ResearchEvidence:
    trace_path: str | None = None
    trace_created_at: str | None = None
    tool_call_count: int = 0
    fetched_urls: list[str] = field(default_factory=list)


@dataclass
class FieldSourceEntry:
    """Per-field source attribution with DB match flags."""
    sources: list[str] = field(default_factory=list)
    matches_windfarm_db: bool | None = None   # None = field not in windfarm DB
    matches_turbine_db: bool | None = None    # None = field not in turbine DB


@dataclass
class WindFarmResearchReport:
    wind_farm_id: str
    classification: str
    confidence: str
    verification_summary: str
    verified_fields: VerifiedWindFarmFields = field(default_factory=VerifiedWindFarmFields)
    field_sources: dict[str, FieldSourceEntry] = field(default_factory=dict)
    issues: list[DeepResearchIssue] = field(default_factory=list)
    recent_developments: list[DeepResearchRecentDevelopment] = field(default_factory=list)
    source_urls: list[str] = field(default_factory=list)
    evidence: ResearchEvidence = field(default_factory=ResearchEvidence)
    generated_at: str = ""
    model: ModelInfo = field(default_factory=ModelInfo)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


# ---------------------------------------------------------------------------
# Normalizers
# ---------------------------------------------------------------------------


def normalize_classification(value: object) -> str:
    if isinstance(value, str) and value in VALID_CLASSIFICATIONS:
        return value
    return "other"


def normalize_confidence(value: object) -> str:
    if isinstance(value, str) and value in VALID_CONFIDENCES:
        return value
    return "low"


def normalize_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if isinstance(item, str) and item.strip()]


def normalize_evidence(value: object) -> ResearchEvidence:
    if isinstance(value, ResearchEvidence):
        return value
    if not isinstance(value, dict):
        return ResearchEvidence()

    def _str(v: object) -> str | None:
        return v.strip() if isinstance(v, str) and v.strip() else None

    def _int(v: object) -> int:
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            return v
        if isinstance(v, float) and not isinstance(v, bool) and v.is_integer() and v >= 0:
            return int(v)
        return 0

    return ResearchEvidence(
        trace_path=_str(value.get("trace_path")),
        trace_created_at=_str(value.get("trace_created_at")),
        tool_call_count=_int(value.get("tool_call_count")),
        fetched_urls=normalize_string_list(value.get("fetched_urls")),
    )


def normalize_status(value: object) -> str | None:
    """Map raw EMODnet statuses or free-text to the canonical research status."""
    if not isinstance(value, str) or not value.strip():
        return None

    v = value.strip()

    # Exact match first
    if v in RESEARCH_STATUSES:
        return v

    # Case-insensitive fuzzy mapping
    lower = v.lower()
    mapping: dict[str, str] = {
        "production": "Fully Commissioned",
        "operational": "Fully Commissioned",
        "fully commissioned": "Fully Commissioned",
        "commissioned": "Fully Commissioned",
        "construction": "Under Construction",
        "under construction": "Under Construction",
        "pre-construction": "Pre-Construction",
        "preconstruction": "Pre-Construction",
        "approved": "Consent Authorised",
        "consent authorised": "Consent Authorised",
        "consent authorized": "Consent Authorised",
        "consented": "Consent Authorised",
        "consent application submitted": "Consent Application Submitted",
        "application submitted": "Consent Application Submitted",
        "planned": "Consent Application Submitted",
        "development zone": "Development Zone / lease area",
        "development zone / lease area": "Development Zone / lease area",
        "lease area": "Development Zone / lease area",
        "concept": "Concept",
        "test site": "Fully Commissioned",
    }

    return mapping.get(lower, None)


def normalize_date(value: object) -> str | None:
    """Normalize partial date strings to YYYY-MM-DD for Postgres date columns.

    Accepts: "2019-06-14", "2019-06", "2019", or None/empty.
    """
    import re

    if not isinstance(value, str) or not value.strip():
        return None

    v = value.strip()

    # Already full date
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return v

    # Year-month only → append -01
    if re.fullmatch(r"\d{4}-\d{2}", v):
        return f"{v}-01"

    # Year only → append -01-01
    if re.fullmatch(r"\d{4}", v):
        return f"{v}-01-01"

    return None


def normalize_verified_fields(value: object) -> VerifiedWindFarmFields:
    if not isinstance(value, dict):
        return VerifiedWindFarmFields()

    def _num(v: object) -> float | None:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        return None

    def _int(v: object) -> int | None:
        if isinstance(v, int) and not isinstance(v, bool):
            return v
        if isinstance(v, float) and v == int(v):
            return int(v)
        return None

    def _str(v: object) -> str | None:
        return v if isinstance(v, str) and v.strip() else None

    return VerifiedWindFarmFields(
        status=normalize_status(value.get("status")),
        stakeholders=normalize_string_list(value.get("stakeholders")),
        capacity_mw=_num(value.get("capacity_mw")),
        mec_mw=_num(value.get("mec_mw")),
        n_turbines=_int(value.get("n_turbines")),
        turbine_model=_str(value.get("turbine_model")),
        turbine_oem=_str(value.get("turbine_oem")),
        turbine_rated_power_mw=_num(value.get("turbine_rated_power_mw")),
        turbine_rotor_diameter_m=_num(value.get("turbine_rotor_diameter_m")),
        hub_height_m=_num(value.get("hub_height_m")),
        foundation_type=_str(value.get("foundation_type")),
        fully_commissioned_date=normalize_date(value.get("fully_commissioned_date")),
    )


def normalize_issues(value: object) -> list[DeepResearchIssue]:
    if not isinstance(value, list):
        return []

    out: list[DeepResearchIssue] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        code = item.get("code", "")
        out.append(
            DeepResearchIssue(
                code=code if code in VALID_ISSUE_CODES else "low_confidence",
                field=item.get("field", "classification") if item.get("field") in VALID_ISSUE_FIELDS else "classification",
                description=str(item.get("description", "No description provided.")),
            )
        )
    return out


def normalize_recent_developments(value: object) -> list[DeepResearchRecentDevelopment]:
    if not isinstance(value, list):
        return []

    out: list[DeepResearchRecentDevelopment] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        source_url = item.get("source_url", "")
        if not isinstance(source_url, str) or not source_url.strip():
            continue
        out.append(
            DeepResearchRecentDevelopment(
                title=str(item.get("title", "Untitled update")),
                date=normalize_date(item.get("date")),
                summary=str(item.get("summary", "No summary provided.")),
                source_url=source_url.strip(),
            )
        )
    return out


def normalize_field_sources(value: object) -> dict[str, FieldSourceEntry]:
    """Parse the LLM's field_sources mapping into FieldSourceEntry objects."""
    if not isinstance(value, dict):
        return {}

    def _dedupe(urls: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for url in urls:
            clean = url.strip()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            out.append(clean)
        return out

    result: dict[str, FieldSourceEntry] = {}
    for field_name, urls in value.items():
        if field_name not in VERIFIED_FIELD_NAMES:
            continue
        if isinstance(urls, list):
            clean = [str(u).strip() for u in urls if isinstance(u, str) and u.strip()]
        elif isinstance(urls, str) and urls.strip():
            clean = [urls.strip()]
        else:
            clean = []
        clean = _dedupe(clean)
        if clean:
            result[field_name] = FieldSourceEntry(sources=clean)
    return result


def _merge_source_urls(
    source_urls: list[str],
    field_sources: dict[str, FieldSourceEntry],
    recent_developments: list[DeepResearchRecentDevelopment],
) -> list[str]:
    """Ensure source_urls includes field-level and recent-development URLs."""
    seen: set[str] = set()
    merged: list[str] = []

    def _add(url: str) -> None:
        clean = url.strip()
        if not clean or clean in seen:
            return
        seen.add(clean)
        merged.append(clean)

    for url in source_urls:
        _add(url)
    for entry in field_sources.values():
        for url in entry.sources:
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                _add(url)
    for item in recent_developments:
        if item.source_url.startswith(("http://", "https://")):
            _add(item.source_url)

    return merged


def compute_db_matches(
    verified: VerifiedWindFarmFields,
    field_sources: dict[str, FieldSourceEntry],
    seed,
) -> dict[str, FieldSourceEntry]:
    """Compare verified values against seed data and set match flags.

    Modifies field_sources in-place and returns it. Creates entries for fields
    that have values but no LLM-provided sources.

    Windfarm DB (EMODnet) fields: status, capacity_mw, n_turbines
    Turbine DB (EuroWindWakes) fields: turbine_model, turbine_oem,
        turbine_rated_power_mw, turbine_rotor_diameter_m, hub_height_m
    """
    from boundary_layer_research.seed import ResearchSeed
    if not isinstance(seed, ResearchSeed):
        return field_sources

    vf = verified

    def _ensure(name: str) -> FieldSourceEntry:
        if name not in field_sources:
            field_sources[name] = FieldSourceEntry()
        return field_sources[name]

    def _close(a: float | None, b: float | None, tol: float = 0.01) -> bool | None:
        """True if both present and within relative tolerance, False if mismatch, None if either missing."""
        if a is None or b is None:
            return None
        if b == 0:
            return a == 0
        return abs(a - b) / max(abs(a), abs(b)) < tol

    def _str_match(a: str | None, b: str | None) -> bool | None:
        if a is None or b is None:
            return None
        return a.strip().lower() == b.strip().lower()

    # --- Windfarm DB matches (EMODnet) ---
    # status
    if vf.status is not None and seed.status is not None:
        entry = _ensure("status")
        mapped = normalize_status(seed.status)
        entry.matches_windfarm_db = (mapped == vf.status) if mapped else None

    # capacity_mw
    if vf.capacity_mw is not None:
        entry = _ensure("capacity_mw")
        entry.matches_windfarm_db = _close(vf.capacity_mw, seed.total_capacity_mw)

    # n_turbines
    if vf.n_turbines is not None:
        entry = _ensure("n_turbines")
        entry.matches_windfarm_db = (vf.n_turbines == seed.turbine_count) if seed.turbine_count is not None else None

    # --- Turbine DB matches (EuroWindWakes) ---
    # Use the first (most common) turbine spec
    if seed.turbine_specs:
        ts = seed.turbine_specs[0]  # most common spec

        if vf.turbine_model is not None:
            entry = _ensure("turbine_model")
            entry.matches_turbine_db = _str_match(vf.turbine_model, ts.turbine_type)

        if vf.turbine_oem is not None:
            entry = _ensure("turbine_oem")
            entry.matches_turbine_db = _str_match(vf.turbine_oem, ts.manufacturer)

        if vf.turbine_rated_power_mw is not None:
            entry = _ensure("turbine_rated_power_mw")
            entry.matches_turbine_db = _close(vf.turbine_rated_power_mw, ts.rated_power_mw)

        if vf.turbine_rotor_diameter_m is not None:
            entry = _ensure("turbine_rotor_diameter_m")
            entry.matches_turbine_db = _close(vf.turbine_rotor_diameter_m, ts.rotor_diameter_m)

        if vf.hub_height_m is not None:
            entry = _ensure("hub_height_m")
            entry.matches_turbine_db = _close(vf.hub_height_m, ts.hub_height_m)

        # n_turbines cross-check against turbine DB total
        if vf.n_turbines is not None and seed.turbine_db_total > 0:
            entry = _ensure("n_turbines")
            entry.matches_turbine_db = (vf.n_turbines == seed.turbine_db_total)

    return field_sources


_TURBINE_DB_SOURCE = "turbine_database (EuroWindWakes) — not verified by web search"
_WINDFARM_DB_SOURCE = "windfarm_database (EMODnet) — not verified by web search"


def _backfill_from_windfarm_db(
    verified: VerifiedWindFarmFields,
    field_sources: dict[str, FieldSourceEntry],
    seed,
) -> None:
    """Fill null wind-farm-level fields from the EMODnet windfarm DB.

    Covers: status, capacity_mw, n_turbines.
    """
    from boundary_layer_research.seed import ResearchSeed
    if not isinstance(seed, ResearchSeed):
        return

    # status
    if verified.status is None and seed.status is not None:
        mapped = normalize_status(seed.status)
        if mapped is not None:
            verified.status = mapped
            field_sources["status"] = FieldSourceEntry(
                sources=[_WINDFARM_DB_SOURCE],
                matches_windfarm_db=True,
            )

    # capacity_mw
    if verified.capacity_mw is None and seed.total_capacity_mw is not None and seed.total_capacity_mw > 0:
        verified.capacity_mw = seed.total_capacity_mw
        field_sources["capacity_mw"] = FieldSourceEntry(
            sources=[_WINDFARM_DB_SOURCE],
            matches_windfarm_db=True,
        )

    # n_turbines (only if not already filled by turbine DB fallback, and >0)
    if verified.n_turbines is None and seed.turbine_count is not None and seed.turbine_count > 0:
        verified.n_turbines = seed.turbine_count
        field_sources["n_turbines"] = FieldSourceEntry(
            sources=[_WINDFARM_DB_SOURCE],
            matches_windfarm_db=True,
        )


def _backfill_from_turbine_db(
    verified: VerifiedWindFarmFields,
    field_sources: dict[str, FieldSourceEntry],
    seed,
) -> None:
    """Fill null turbine-spec fields from the turbine DB when available.

    Sets the source to a clear marker so the front-end can distinguish
    verified values from database fallbacks.
    """
    from boundary_layer_research.seed import ResearchSeed
    if not isinstance(seed, ResearchSeed) or not seed.turbine_specs:
        return

    ts = seed.turbine_specs[0]  # most common spec

    def _fill_float(field_name: str, db_val: float | None) -> None:
        if getattr(verified, field_name) is None and db_val is not None:
            setattr(verified, field_name, db_val)
            field_sources[field_name] = FieldSourceEntry(
                sources=[_TURBINE_DB_SOURCE],
                matches_turbine_db=True,
            )

    def _fill_str(field_name: str, db_val: str | None) -> None:
        if getattr(verified, field_name) is None and db_val is not None:
            setattr(verified, field_name, db_val)
            field_sources[field_name] = FieldSourceEntry(
                sources=[_TURBINE_DB_SOURCE],
                matches_turbine_db=True,
            )

    _fill_float("hub_height_m", ts.hub_height_m)
    _fill_float("turbine_rotor_diameter_m", ts.rotor_diameter_m)
    _fill_float("turbine_rated_power_mw", ts.rated_power_mw)
    _fill_str("turbine_model", ts.turbine_type)
    _fill_str("turbine_oem", ts.manufacturer)

    # Also backfill n_turbines from turbine DB total if null
    if verified.n_turbines is None and seed.turbine_db_total > 0:
        verified.n_turbines = seed.turbine_db_total
        field_sources["n_turbines"] = FieldSourceEntry(
            sources=[_TURBINE_DB_SOURCE],
            matches_turbine_db=True,
        )


def normalize_report(
    raw: dict,
    wind_farm_id: str,
    model_name: str = "trajectorykit-local",
    seed=None,
    evidence: object | None = None,
) -> WindFarmResearchReport:
    """Validate and normalize raw JSON from TrajectoryKit into a WindFarmResearchReport."""
    verified = normalize_verified_fields(raw.get("verified_fields"))
    field_sources = normalize_field_sources(raw.get("field_sources"))
    normalized_evidence = normalize_evidence(evidence)
    issues = normalize_issues(raw.get("issues"))
    recent_developments = normalize_recent_developments(raw.get("recent_developments"))

    # Compute DB match flags from seed data
    if seed is not None:
        field_sources = compute_db_matches(verified, field_sources, seed)
        _backfill_from_turbine_db(verified, field_sources, seed)
        _backfill_from_windfarm_db(verified, field_sources, seed)

    source_urls = _merge_source_urls(
        normalize_string_list(raw.get("source_urls")),
        field_sources,
        recent_developments,
    )

    return WindFarmResearchReport(
        wind_farm_id=wind_farm_id,
        classification=normalize_classification(raw.get("classification")),
        confidence=normalize_confidence(raw.get("confidence")),
        verification_summary=str(raw.get("verification_summary", "No summary was returned by the research model.")),
        verified_fields=verified,
        field_sources=field_sources,
        issues=issues,
        recent_developments=recent_developments,
        source_urls=source_urls,
        evidence=normalized_evidence,
        generated_at=datetime.now(timezone.utc).isoformat(),
        model=ModelInfo(provider="trajectorykit", name=model_name),
    )


def make_error_report(
    wind_farm_id: str,
    message: str,
    model_name: str = "trajectorykit-local",
    evidence: object | None = None,
) -> WindFarmResearchReport:
    """Return a minimal error report when research fails."""
    return WindFarmResearchReport(
        wind_farm_id=wind_farm_id,
        classification="other",
        confidence="low",
        verification_summary=message,
        issues=[
            DeepResearchIssue(
                code="source_not_accessible",
                field="classification",
                description=message,
            )
        ],
        evidence=normalize_evidence(evidence),
        generated_at=datetime.now(timezone.utc).isoformat(),
        model=ModelInfo(provider="trajectorykit", name=model_name),
    )
