"""Build LLM prompts for wind farm deep research."""

from __future__ import annotations

from dataclasses import dataclass
import json

from boundary_layer_research.seed import ResearchSeed

OUTPUT_SCHEMA = """\
{
  "classification": "offshore_wind" | "tidal" | "development_zone" | "other",
  "confidence": "low" | "medium" | "high",
  "verification_summary": "<2-3 sentence summary of findings>",
  "verified_fields": {
    "status": "Fully Commissioned" | "Under Construction" | "Pre-Construction" | "Consent Authorised" | "Consent Application Submitted" | "Development Zone / lease area" | "Concept",
    "stakeholders": ["<Owner Name (XX%)>", ...],  // include equity % where known
    "capacity_mw": <number or null>,
    "mec_mw": <number or null>,
    "n_turbines": <integer or null>,
    "turbine_model": "<string or null>",
    "turbine_oem": "<string or null>",
    "turbine_rated_power_mw": <number or null>,
    "turbine_rotor_diameter_m": <number or null>,
    "hub_height_m": <number or null>,
    "foundation_type": "<string or null>",
    "fully_commissioned_date": "<YYYY-MM-DD or null>"
  },
  "field_sources": {
    "<field_name>": ["<url>", ...],
    // Map EVERY verified_fields key to the URL(s) where you found its value.
    // If a field is null, omit it or set to [].
  },
  "issues": [
    {"code": "<issue_code>", "field": "<field_name>", "description": "<explanation>"}
  ],
  "recent_developments": [
    {"title": "<headline>", "date": "<YYYY-MM-DD or null>", "summary": "<1-2 sentences>", "source_url": "<url>"}
  ],
  "source_urls": ["<url>", ...]
}\
"""

FIELD_SCHEMA_SNIPPETS: dict[str, str] = {
    "status": '"status": "Fully Commissioned" | "Under Construction" | "Pre-Construction" | "Consent Authorised" | "Consent Application Submitted" | "Development Zone / lease area" | "Concept"',
    "stakeholders": '"stakeholders": ["<Owner Name (XX%)>", ...]',
    "capacity_mw": '"capacity_mw": <number or null>',
    "mec_mw": '"mec_mw": <number or null>',
    "n_turbines": '"n_turbines": <integer or null>',
    "turbine_model": '"turbine_model": "<string or null>"',
    "turbine_oem": '"turbine_oem": "<string or null>"',
    "turbine_rated_power_mw": '"turbine_rated_power_mw": <number or null>',
    "turbine_rotor_diameter_m": '"turbine_rotor_diameter_m": <number or null>',
    "hub_height_m": '"hub_height_m": <number or null>',
    "foundation_type": '"foundation_type": "<string or null>"',
    "fully_commissioned_date": '"fully_commissioned_date": "<YYYY-MM-DD or null>"',
}

FIELD_GUIDANCE: dict[str, str] = {
    "status": 'Map the asset to one canonical status: "Fully Commissioned", "Under Construction", "Pre-Construction", "Consent Authorised", "Consent Application Submitted", "Development Zone / lease area", or "Concept".',
    "stakeholders": "List current owners / equity partners with percentages where known. Prefer current official ownership sources over older summaries.",
    "capacity_mw": "Installed or planned site capacity in MW.",
    "mec_mw": "Maximum export / generating / grid capacity in MW. Prefer regulator, consent, or grid-connection sources.",
    "n_turbines": "Total number of turbines installed or planned for the in-scope asset.",
    "turbine_model": 'Turbine model designation such as "V164-10.0 MW".',
    "turbine_oem": 'Turbine manufacturer such as "Vestas" or "Siemens Gamesa".',
    "turbine_rated_power_mw": "Rated power per turbine in MW.",
    "turbine_rotor_diameter_m": "Rotor diameter in metres. Prefer OEM or specification sources.",
    "hub_height_m": "Hub height in metres above sea level. Prefer OEM or specification sources and avoid copying the seed without web confirmation.",
    "foundation_type": 'Foundation technology such as "jacket", "monopile", or "floating semi-submersible".',
    "fully_commissioned_date": "Use ISO format YYYY-MM-DD when the full project became fully operational.",
}

ISSUE_GUIDANCE = """\
Issue codes:
- "non_offshore_wind_asset" — asset is not offshore wind
- "value_mismatch" — database value differs from verified value
- "missing_value" — field could not be verified
- "low_confidence" — evidence is weak or conflicting
- "source_not_accessible" — relevant sources could not be accessed\
"""


@dataclass(frozen=True)
class CategoryDefinition:
    name: str
    title: str
    field_names: tuple[str, ...]
    purpose: str
    source_priority: str
    search_guidance: tuple[str, ...]
    include_classification: bool = False
    include_recent_developments: bool = False


CATEGORY_DEFINITIONS: dict[str, CategoryDefinition] = {
    "overview": CategoryDefinition(
        name="overview",
        title="General overview",
        field_names=(
            "status",
            "stakeholders",
            "capacity_mw",
            "n_turbines",
            "foundation_type",
            "fully_commissioned_date",
        ),
        purpose=(
            "Verify whether the asset is an offshore wind farm and establish the main project facts: status, "
            "current ownership, overall capacity, turbine count, foundation type, commissioning date, and recent developments."
        ),
        source_priority=(
            "Prefer the official project/developer/operator site first, then recent owner press releases and regulator sources."
        ),
        search_guidance=(
            'Search for the project official website, current ownership / equity stake, and an operational or commissioning announcement.',
            "Use at least one recent ownership source when stakeholders have changed recently.",
        ),
        include_classification=True,
        include_recent_developments=True,
    ),
    "turbine_specs": CategoryDefinition(
        name="turbine_specs",
        title="Turbine specifications",
        field_names=(
            "turbine_model",
            "turbine_oem",
            "turbine_rated_power_mw",
            "turbine_rotor_diameter_m",
        ),
        purpose="Verify the turbine model and core specification values used at the project.",
        source_priority="Prefer OEM product / launch / specification pages, then official project pages that name the turbine.",
        search_guidance=(
            "Search for the exact turbine model used by the project before looking up OEM specifications.",
            "Fetch at least one OEM page when available.",
        ),
    ),
    "hub_height": CategoryDefinition(
        name="hub_height",
        title="Hub height",
        field_names=("hub_height_m",),
        purpose="Verify hub height only. This field is difficult and should be isolated from the broader project summary.",
        source_priority="Prefer OEM product pages, technical specification pages, or authoritative turbine databases over generic summaries.",
        search_guidance=(
            "Use targeted queries combining the project name and turbine model with hub height terms.",
            "Do not reuse rotor diameter or rated power sources unless they also explicitly state hub height.",
        ),
    ),
    "grid_export": CategoryDefinition(
        name="grid_export",
        title="Grid export / MEC",
        field_names=("mec_mw",),
        purpose="Verify maximum export / generating capacity only.",
        source_priority="Prefer regulator, consent-order, planning, marine licensing, or grid-connection sources first.",
        search_guidance=(
            'Search for "maximum export capacity", "maximum generating capacity", "MEC", and consent / variation documents.',
            "If the source is consent-based rather than an operational fact, say so in issues.",
        ),
    ),
}

CATEGORY_ORDER: tuple[str, ...] = tuple(CATEGORY_DEFINITIONS.keys())


def _serialize_seed(seed: ResearchSeed, *, compact: bool = False) -> dict:
    """Serialize the seed record for prompt use, omitting bulky geometry from prompts."""
    payload = seed.to_dict()
    payload.pop("geometry_wkt", None)
    if compact:
        payload.pop("created_at", None)
    return payload


def _serialize_compact_context(context: object) -> str:
    """Serialize optional known-context JSON compactly for prompt use."""
    if not isinstance(context, dict) or not context:
        return ""
    return json.dumps(context, indent=2, default=str)


def _render_verified_fields_schema(field_names: tuple[str, ...]) -> str:
    lines = [f"    {FIELD_SCHEMA_SNIPPETS[field_name]}" for field_name in field_names]
    return "\n".join(lines)


def _render_field_guidance(field_names: tuple[str, ...]) -> str:
    return "\n".join(f"- **{field_name}**: {FIELD_GUIDANCE[field_name]}" for field_name in field_names)


def _build_category_output_schema(category: CategoryDefinition) -> str:
    parts = ["{", '  "verification_summary": "<1-2 sentence category summary>",']
    if category.include_classification:
        parts.append('  "classification": "offshore_wind" | "tidal" | "development_zone" | "other",')
    parts.extend(
        [
            "  \"verified_fields\": {",
            _render_verified_fields_schema(category.field_names),
            "  },",
            "  \"field_sources\": {",
            '    "<field_name>": ["<url>", ...]',
            "  },",
            "  \"issues\": [",
            '    {"code": "<issue_code>", "field": "<field_name>", "description": "<explanation>"}',
            "  ],",
        ]
    )
    if category.include_recent_developments:
        parts.extend(
            [
                '  "recent_developments": [',
                '    {"title": "<headline>", "date": "<YYYY-MM-DD or null>", "summary": "<1-2 sentences>", "source_url": "<url>"}',
                "  ],",
            ]
        )
    parts.extend(
        [
            '  "source_urls": ["<url>", ...]',
            "}",
        ]
    )
    return "\n".join(parts)


def build_category_prompt(
    seed: ResearchSeed,
    category_name: str,
    *,
    known_context: dict | None = None,
    extra_instructions: str | None = None,
    compact_seed: bool = True,
) -> str:
    """Construct a compact category-specific verification prompt."""
    category = CATEGORY_DEFINITIONS[category_name]
    seed_json = json.dumps(_serialize_seed(seed, compact=compact_seed), indent=2, default=str)
    context_json = _serialize_compact_context(known_context)
    extra_block = ""
    if isinstance(extra_instructions, str) and extra_instructions.strip():
        extra_block = f"## Additional Guidance\n\n{extra_instructions.strip()}\n\n"

    context_block = ""
    if context_json:
        context_block = (
            "## Known context from earlier passes\n\n"
            "Use this as helpful context, but still verify this category with web evidence instead of copying it blindly.\n\n"
            f"{context_json}\n\n"
        )

    guidance = "\n".join(f"{index + 1}. {line}" for index, line in enumerate(category.search_guidance))
    classification_guidance = ""
    if category.include_classification:
        classification_guidance = "\n- **classification**: Confirm whether this is offshore wind, tidal, a development zone, or other."
    recent_developments_guidance = ""
    if category.include_recent_developments:
        recent_developments_guidance = (
            "\n- **recent_developments**: Include up to 3 updates from the last 24 months with dates and source URLs."
        )
    return f"""You are verifying one category of an offshore wind farm research report using web sources.

Category: **{category.title}**

Your job in this pass is to verify ONLY the in-scope fields for this category, gather web-backed sources for them, and report any issues. Do not try to complete the whole wind farm report in this pass.

## Category purpose

{category.purpose}

## In-scope fields

{_render_field_guidance(category.field_names)}
{classification_guidance}{recent_developments_guidance}

## Output JSON Schema

{_build_category_output_schema(category)}

{extra_block}## Mandatory rules

1. You MUST call `search_web` before citing source URLs.
2. You MUST call `fetch_webpage` on at least 2 relevant pages, including at least 1 official/OEM/regulator page where applicable, before returning JSON.
3. Only populate the in-scope fields for this category. Leave out-of-scope fields out of the JSON entirely.
4. Every non-null in-scope field must have supporting web URLs in `field_sources`.
5. If a field cannot be verified, set it to `null` (or omit it for lists only when truly empty) and add a `missing_value`, `low_confidence`, or `source_not_accessible` issue.
6. Do not copy from the seed record without web confirmation.

## Source priority

{category.source_priority}

## Search guidance

{guidance}

## Issue handling

{ISSUE_GUIDANCE}

{context_block}## Seed Record

{seed_json}

Return ONLY the JSON object. No markdown fences, no extra text.
"""


def build_synthesis_prompt(
    seed: ResearchSeed,
    *,
    merged_candidate: dict,
    pass_summaries: dict[str, str] | None = None,
    extra_instructions: str | None = None,
) -> str:
    """Construct the compact final synthesis prompt from category outputs."""
    seed_json = json.dumps(_serialize_seed(seed, compact=True), indent=2, default=str)
    candidate_json = json.dumps(merged_candidate, indent=2, default=str)
    summaries_json = json.dumps(pass_summaries or {}, indent=2, default=str)
    extra_block = ""
    if isinstance(extra_instructions, str) and extra_instructions.strip():
        extra_block = f"## Additional Guidance\n\n{extra_instructions.strip()}\n\n"

    return f"""You are performing the final synthesis pass for an offshore wind farm verification report.

The earlier category passes already searched the web and gathered evidence. Your job is to turn the merged category outputs into the final report JSON.

## Final output schema

{OUTPUT_SCHEMA}

{extra_block}## Synthesis rules

1. Use the merged category candidate as your source of truth for `verified_fields`, `field_sources`, and `source_urls`.
2. Do not invent new URLs or new verified values that are not supported by the merged candidate.
3. Keep unsupported fields null.
4. Write a clean final `verification_summary`, choose the best `classification`, and set `confidence` based on the strength of the provided evidence.
5. Preserve or clarify issues when values are weak, conflicting, or differ from the seed record.
6. Use `recent_developments` only from the supplied candidate / summaries. Focus on the last 24 months.
7. Avoid additional tool use unless the supplied category outputs are genuinely inconsistent. Prefer synthesis over new searching.

## Category summaries

{summaries_json}

## Merged candidate

{candidate_json}

## Seed Record

{seed_json}

Return ONLY the JSON object. No markdown fences, no extra text.
"""


def build_prompt(
    seed: ResearchSeed,
    *,
    compact_seed: bool = False,
    extra_instructions: str | None = None,
) -> str:
    """Construct the legacy monolithic research prompt from a wind farm seed record."""
    seed_json = json.dumps(_serialize_seed(seed, compact=compact_seed), indent=2, default=str)
    retry_guidance = ""
    if isinstance(extra_instructions, str) and extra_instructions.strip():
        retry_guidance = f"## Additional Guidance\n\n{extra_instructions.strip()}\n\n"

    return f"""You are an offshore wind farm data verification specialist. Your task is to research and verify the details of an offshore wind energy asset using web sources.

You are given a seed record from a geospatial database. Research the wind farm online and return a structured verification report as STRICT JSON matching the schema below.

## Output JSON Schema

{OUTPUT_SCHEMA}

{retry_guidance}## Field Definitions

- **classification**: Whether this record is truly an offshore wind farm. Flag as:
  - `"tidal"` if the asset is a tidal energy project
  - `"development_zone"` if this is a lease area or development zone, not a specific project
  - `"other"` if the asset is not offshore wind (met mast, onshore wind, wave energy, etc.)
  - `"offshore_wind"` for confirmed offshore wind farms

- **status**: Map the current project status to one of these canonical values:
  - `"Fully Commissioned"` — operating / production / fully built
  - `"Under Construction"` — construction ongoing
  - `"Pre-Construction"` — consented and preparing for construction (FID taken, contracts awarded)
  - `"Consent Authorised"` — planning permission granted but not yet in pre-construction
  - `"Consent Application Submitted"` — planning application submitted, awaiting decision
  - `"Development Zone / lease area"` — seabed lease awarded but no specific project application yet
  - `"Concept"` — early stage, no formal application

- **stakeholders**: List of **current** project owners, developers, and equity partners with ownership percentages where known (e.g. ["Ørsted (50%)", "Eversource (50%)"]). Ownership structures change frequently — always verify against the most recent sources. Prioritise the developer/operator's own website and recent press releases over older Wikipedia or news articles. If a project has been sold or equity has changed hands, report the **current** owners, not the original developers.

- **capacity_mw**: Total installed or planned site capacity in MW

- **mec_mw**: Maximum Export Capacity — the grid connection capacity in MW (may differ from installed capacity)

- **n_turbines**: Total number of turbines installed or planned

- **turbine_model**: Turbine model designation (e.g. "SG 14-222 DD", "V164-8.0 MW")

- **turbine_oem**: Turbine manufacturer (e.g. "Siemens Gamesa", "Vestas")

- **turbine_rated_power_mw**: Individual turbine rated power in MW

- **turbine_rotor_diameter_m**: Rotor diameter in meters

- **hub_height_m**: Hub height above sea level in meters

- **foundation_type**: Foundation technology (e.g. "monopile", "jacket", "floating semi-submersible", "gravity-based")

- **fully_commissioned_date**: Date the project was fully commissioned (all turbines generating). Use ISO format YYYY-MM-DD. Set null if not yet commissioned or unknown.

- **field_sources**: For **every** field in `verified_fields` that has a non-null value, provide the list of URLs where you found or confirmed that value. This enables per-field source traceability. Example:
  ```
  "field_sources": {{
    "capacity_mw": ["https://developer-site.com/project", "https://4coffshore.com/..."],
    "hub_height_m": ["https://vestas.com/v164"],
    "stakeholders": ["https://sse.com/news/..."]
  }}
  ```

## Issue Codes

When a field cannot be verified or has problems, add an entry to `issues`:
- `"non_offshore_wind_asset"` — record is not an offshore wind farm
- `"value_mismatch"` — database value differs from verified value
- `"missing_value"` — field could not be found in any source
- `"low_confidence"` — found conflicting information
- `"source_not_accessible"` — relevant sources could not be accessed

## Mandatory Tool Usage

1. You MUST call `search_web` before citing external source URLs.
2. You MUST call `fetch_webpage` on at least 2 relevant pages, including at least 1 official source, before returning your final JSON.
3. If search or webpage fetching fails, do NOT answer from memory or from the seed record alone. Return low confidence, leave unverifiable fields as `null`, and add `source_not_accessible` or `missing_value` issues as appropriate.
4. Any URL listed in `field_sources` or `source_urls` must come from `search_web` results or a page you fetched with `fetch_webpage`.
5. Any non-null value in `verified_fields` must have at least one web-backed URL in `field_sources`. If you cannot support a value with web evidence, set it to `null`.

## Research Guidelines

1. **Priority sources**: Official developer/operator websites, national regulator/planning databases (e.g. UK Planning Inspectorate, BSH Germany, Energistyrelsen Denmark), 4C Offshore, WindEurope, The Crown Estate, OEM press releases.
2. **Verification**: Cross-reference at least 2 sources for key numeric fields and stakeholders (capacity, turbines, dimensions, ownership) whenever that information is available online.
3. **Recency**: Ownership and stakeholder data changes frequently. Always prefer the most recent source. For `recent_developments`, focus on the last 24 months. When searching for stakeholders, include terms like "current owner", "equity stake", or "acquisition" to find up-to-date ownership structures.
4. **Completeness**: If a field cannot be verified, set it to `null` and add an issue with code `"missing_value"`.
5. **Accuracy**: Only include claims that have supporting source URLs. Do not fabricate information.
6. **Dates**: Use ISO 8601 format (YYYY-MM-DD) wherever possible.
7. **Deep verification**: After searching, use the `fetch_webpage` tool to read the full content of the most relevant 2-3 pages (official developer sites, 4C Offshore project pages, regulator databases). Search snippets alone often miss specific numeric values like rotor diameter, hub height, MEC, and foundation type. Always fetch at least one authoritative page before finalising your report.
8. **Null field follow-up**: Before producing your final JSON, review all `verified_fields`. For any field that is still `null` (especially `hub_height_m`, `turbine_rotor_diameter_m`, `mec_mw`), perform at least one additional targeted search (e.g. `"<wind farm name> hub height metres"` or `"<turbine model> specifications rotor diameter hub height"`). Also try fetching the OEM's product page for the specific turbine model. Only set a field to `null` after this targeted search fails.
9. **Source attribution**: Populate `field_sources` for every non-null field in `verified_fields`. Each entry must contain only URLs you actually visited or found in search results that confirm the value. Do not guess URLs.
10. **Quality verifier**: Your draft will be audited after generation. Drafts are likely to be rejected if they cite only one URL for key numeric fields/stakeholders, if they miss targeted searches for unresolved turbine dimensions/MEC, or if cited URLs do not match the search/fetch evidence from the trace.

## Seed Record

The seed record below contains data from two databases:
- **Wind farm database** (EMODnet): site-level information (name, status, capacity, location, geometry).
- **Turbine database** (EuroWindWakes): per-turbine metadata aggregated into distinct specifications. This database is generally very accurate for operational wind farms. The `turbine_database` section (if present) shows the distinct turbine types, counts, and specs found at this site. **Your task is to verify these values against web sources** — do not blindly copy them into your report. If the turbine database says hub_height is 120 m, search for independent confirmation.

{seed_json}

Return ONLY the JSON object. No markdown fences, no extra text.
"""
