from types import SimpleNamespace

from boundary_layer_research.prompt import build_category_prompt, build_synthesis_prompt
from boundary_layer_research.runner import (
    PassArtifact,
    _build_evidence,
    _combine_traces,
    _deserialize_pass_artifact,
    _execute_category_pipeline,
    _limit_report_to_category,
    _merge_category_reports,
    _resolve_parallel_category_names,
)
from boundary_layer_research.schema import ResearchEvidence, normalize_report
from boundary_layer_research.seed import ResearchSeed


def _make_seed() -> ResearchSeed:
    return ResearchSeed(
        id="42",
        name="Example Offshore Wind Farm",
        geometry_wkt="MULTIPOLYGON(((...)))",
        created_at="2026-04-14T00:00:00+00:00",
    )


def _make_trace(*, fetched_urls: list[str]) -> SimpleNamespace:
    tool_calls = [
        SimpleNamespace(
            tool_name="search_web",
            tool_args={"q": "Example Offshore Wind Farm"},
            output="Search backend: DuckDuckGo HTML",
            child_trace=None,
        )
    ]
    tool_calls.extend(
        SimpleNamespace(
            tool_name="fetch_webpage",
            tool_args={"url": url},
            output=f"Content from {url}:\n\nExample page",
            child_trace=None,
        )
        for url in fetched_urls
    )
    return SimpleNamespace(
        turns=[SimpleNamespace(tool_calls=tool_calls)],
        started_at="2026-04-14T12:00:00",
        total_tool_calls=len(tool_calls),
        total_tool_calls_recursive=len(tool_calls),
        compute_recursive_stats=lambda: None,
    )


def test_build_category_prompt_is_scoped_and_omits_geometry():
    prompt = build_category_prompt(
        _make_seed(),
        "hub_height",
        known_context={"turbine_specs": {"verified_fields": {"turbine_model": "V164-10.0 MW"}}},
    )

    assert "geometry_wkt" not in prompt
    assert "MULTIPOLYGON" not in prompt
    assert '"hub_height_m": <number or null>' in prompt
    assert '"mec_mw": <number or null>' not in prompt
    assert "turbine_model" in prompt


def test_build_synthesis_prompt_uses_merged_candidate_not_geometry():
    prompt = build_synthesis_prompt(
        _make_seed(),
        merged_candidate={
            "classification": "offshore_wind",
            "confidence": "medium",
            "verification_summary": "Merged candidate.",
            "verified_fields": {"capacity_mw": 120.0},
            "field_sources": {"capacity_mw": ["https://example.com/capacity"]},
            "issues": [],
            "recent_developments": [],
            "source_urls": ["https://example.com/capacity"],
        },
        pass_summaries={"overview": "Overview summary."},
    )

    assert "MULTIPOLYGON" not in prompt
    assert '"capacity_mw": 120.0' in prompt
    assert "Overview summary." in prompt


def test_limit_report_to_category_removes_out_of_scope_fields():
    report = normalize_report(
        {
            "classification": "offshore_wind",
            "confidence": "medium",
            "verification_summary": "Structured result.",
            "verified_fields": {
                "capacity_mw": 120.0,
                "hub_height_m": 105.0,
                "status": "Fully Commissioned",
            },
            "field_sources": {
                "capacity_mw": ["https://example.com/capacity"],
                "hub_height_m": ["https://example.com/hub-height"],
            },
            "issues": [
                {"code": "low_confidence", "field": "hub_height_m", "description": "Needs more sources."},
                {"code": "value_mismatch", "field": "capacity_mw", "description": "Seed differs."},
            ],
            "recent_developments": [
                {
                    "title": "Recent update",
                    "date": "2026-03-01",
                    "summary": "Recent development summary.",
                    "source_url": "https://example.com/news",
                }
            ],
            "source_urls": [
                "https://example.com/capacity",
                "https://example.com/hub-height",
                "https://example.com/news",
            ],
        },
        "42",
        model_name="test-model",
    )

    limited = _limit_report_to_category(report, "overview")

    assert limited.classification == "offshore_wind"
    assert limited.verified_fields.capacity_mw == 120.0
    assert limited.verified_fields.status == "Fully Commissioned"
    assert limited.verified_fields.hub_height_m is None
    assert "hub_height_m" not in limited.field_sources
    assert [issue.field for issue in limited.issues] == ["capacity_mw"]
    assert len(limited.recent_developments) == 1
    assert "https://example.com/news" in limited.source_urls


def test_merge_category_reports_combines_fields_and_recent_developments():
    overview_report = normalize_report(
        {
            "classification": "offshore_wind",
            "confidence": "medium",
            "verification_summary": "Overview summary.",
            "verified_fields": {
                "status": "Fully Commissioned",
                "capacity_mw": 1075.0,
                "n_turbines": 114,
                "stakeholders": ["SSE Renewables (49%)", "TotalEnergies (25.5%)"],
            },
            "field_sources": {
                "status": ["https://example.com/project"],
                "capacity_mw": ["https://example.com/project", "https://example.com/news"],
                "n_turbines": ["https://example.com/project", "https://example.com/news"],
                "stakeholders": ["https://example.com/owners", "https://example.com/news"],
            },
            "recent_developments": [
                {
                    "title": "Recent update",
                    "date": "2026-03-01",
                    "summary": "Recent development summary.",
                    "source_url": "https://example.com/news",
                }
            ],
            "source_urls": ["https://example.com/project", "https://example.com/news", "https://example.com/owners"],
        },
        "42",
        model_name="test-model",
    )
    overview_artifact = PassArtifact("overview", overview_report, evidence=ResearchEvidence())

    turbine_report = normalize_report(
        {
            "classification": "other",
            "confidence": "medium",
            "verification_summary": "Turbine summary.",
            "verified_fields": {
                "turbine_model": "V164-10.0 MW",
                "turbine_oem": "Vestas",
                "turbine_rated_power_mw": 10.0,
                "turbine_rotor_diameter_m": 164.0,
            },
            "field_sources": {
                "turbine_model": ["https://example.com/turbine"],
                "turbine_oem": ["https://example.com/turbine"],
                "turbine_rated_power_mw": ["https://example.com/turbine"],
                "turbine_rotor_diameter_m": ["https://example.com/turbine", "https://example.com/project"],
            },
            "source_urls": ["https://example.com/turbine", "https://example.com/project"],
        },
        "42",
        model_name="test-model",
    )
    turbine_artifact = PassArtifact("turbine_specs", turbine_report, evidence=ResearchEvidence())

    hub_height_report = normalize_report(
        {
            "classification": "other",
            "confidence": "medium",
            "verification_summary": "Hub height summary.",
            "verified_fields": {"hub_height_m": 105.0},
            "field_sources": {
                "hub_height_m": ["https://example.com/specs", "https://example.com/database"]
            },
            "issues": [
                {
                    "code": "value_mismatch",
                    "field": "hub_height_m",
                    "description": "Seed lists 120 m.",
                }
            ],
            "source_urls": ["https://example.com/specs", "https://example.com/database"],
        },
        "42",
        model_name="test-model",
    )
    hub_height_artifact = PassArtifact("hub_height", hub_height_report, evidence=ResearchEvidence())

    merged_candidate, summaries = _merge_category_reports(
        {
            "overview": overview_artifact,
            "turbine_specs": turbine_artifact,
            "hub_height": hub_height_artifact,
        },
        seed=_make_seed(),
    )

    assert merged_candidate["classification"] == "offshore_wind"
    assert merged_candidate["verified_fields"]["capacity_mw"] == 1075.0
    assert merged_candidate["verified_fields"]["turbine_model"] == "V164-10.0 MW"
    assert merged_candidate["verified_fields"]["hub_height_m"] == 105.0
    assert merged_candidate["field_sources"]["hub_height_m"] == [
        "https://example.com/specs",
        "https://example.com/database",
    ]
    assert len(merged_candidate["recent_developments"]) == 1
    assert "https://example.com/news" in merged_candidate["source_urls"]
    assert summaries == {
        "overview": "Overview summary.",
        "turbine_specs": "Turbine summary.",
        "hub_height": "Hub height summary.",
    }


def test_combine_traces_aggregates_tool_counts_and_fetches():
    combined = _combine_traces(
        [
            PassArtifact("overview", normalize_report({}, "42"), trace=_make_trace(fetched_urls=["https://example.com/a"])),
            PassArtifact(
                "turbine_specs",
                normalize_report({}, "42"),
                trace=_make_trace(fetched_urls=["https://example.com/b", "https://example.com/c"]),
            ),
        ]
    )

    evidence = _build_evidence({"trace": combined, "tool_calls": 0}, "artifacts\\traces\\bundle.json")

    assert evidence.trace_path == "artifacts\\traces\\bundle.json"
    assert evidence.tool_call_count == 5
    assert evidence.fetched_urls == [
        "https://example.com/a",
        "https://example.com/b",
        "https://example.com/c",
    ]


def test_deserialize_pass_artifact_rehydrates_trace_payload():
    artifact = _deserialize_pass_artifact(
        {
            "name": "overview",
            "report": normalize_report({}, "42"),
            "trace_payload": {
                "turns": [
                    {
                        "tool_calls": [
                            {
                                "tool_name": "search_web",
                                "tool_args": {"q": "Example Offshore Wind Farm"},
                                "output": "Search backend: DuckDuckGo HTML",
                                "child_trace": None,
                            },
                            {
                                "tool_name": "fetch_webpage",
                                "tool_args": {"url": "https://example.com/project"},
                                "output": "Content from https://example.com/project:\n\nExample page",
                                "child_trace": None,
                            },
                        ]
                    }
                ],
                "started_at": "2026-04-14T12:00:00",
                "total_tool_calls": 2,
                "total_tool_calls_recursive": 2,
            },
            "trace_path": "artifacts\\traces\\overview.json",
            "evidence": ResearchEvidence(),
        }
    )

    evidence = _build_evidence({"trace": artifact.trace, "tool_calls": 0}, artifact.trace_path)

    assert artifact.name == "overview"
    assert evidence.fetched_urls == ["https://example.com/project"]
    assert evidence.trace_path == "artifacts\\traces\\overview.json"


def test_resolve_parallel_category_names_only_enables_cloud_defaults():
    categories = ["overview", "turbine_specs", "hub_height", "grid_export"]

    assert _resolve_parallel_category_names({}, "https://openrouter.ai/api/v1", categories) == [
        "turbine_specs",
        "hub_height",
        "grid_export",
    ]
    assert _resolve_parallel_category_names({}, "http://127.0.0.1:11434/v1", categories) == []


def test_execute_category_pipeline_runs_overview_then_parallel_group(monkeypatch):
    sequential_calls: list[tuple[str, dict]] = []
    parallel_calls: list[dict[str, object]] = []

    def _fake_run_category_pass(**kwargs):
        sequential_calls.append((kwargs["category_name"], kwargs["known_context"]))
        return PassArtifact(
            kwargs["category_name"],
            normalize_report(
                {
                    "classification": "offshore_wind",
                    "confidence": "medium",
                    "verification_summary": f"{kwargs['category_name']} summary",
                },
                "42",
                model_name="test-model",
            ),
        )

    def _fake_run_parallel_category_group(**kwargs):
        parallel_calls.append(
            {
                "category_names": kwargs["category_names"],
                "known_context": kwargs["known_context"],
            }
        )
        return {
            name: PassArtifact(
                name,
                normalize_report(
                    {
                        "classification": "offshore_wind",
                        "confidence": "medium",
                        "verification_summary": f"{name} summary",
                    },
                    "42",
                    model_name="test-model",
                ),
            )
            for name in kwargs["category_names"]
        }

    monkeypatch.setattr("boundary_layer_research.runner._run_category_pass", _fake_run_category_pass)
    monkeypatch.setattr("boundary_layer_research.runner._run_parallel_category_group", _fake_run_parallel_category_group)

    pass_artifacts = _execute_category_pipeline(
        categories=["overview", "turbine_specs", "hub_height", "grid_export"],
        seed=_make_seed(),
        wf_id="42",
        config={},
        model_name="test-model",
        attempt_plan=[{"turn_length": 1, "temperature": 0.1, "max_tokens": 100}],
        dispatch=None,
        tk_agent=None,
        tk_tools=None,
        api_url="https://openrouter.ai/api/v1",
        api_key="test-key",
        verbose=False,
    )

    assert [name for name, _ in sequential_calls] == ["overview"]
    assert len(parallel_calls) == 1
    assert parallel_calls[0]["category_names"] == ["turbine_specs", "hub_height", "grid_export"]
    assert "overview" in parallel_calls[0]["known_context"]
    assert list(pass_artifacts) == ["overview", "turbine_specs", "hub_height", "grid_export"]


def test_execute_category_pipeline_stays_sequential_for_local_api(monkeypatch):
    sequential_calls: list[str] = []

    def _fake_run_category_pass(**kwargs):
        sequential_calls.append(kwargs["category_name"])
        return PassArtifact(
            kwargs["category_name"],
            normalize_report(
                {
                    "classification": "offshore_wind",
                    "confidence": "medium",
                    "verification_summary": f"{kwargs['category_name']} summary",
                },
                "42",
                model_name="test-model",
            ),
        )

    monkeypatch.setattr("boundary_layer_research.runner._run_category_pass", _fake_run_category_pass)
    monkeypatch.setattr(
        "boundary_layer_research.runner._run_parallel_category_group",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("parallel execution should not be used for local APIs")),
    )

    _execute_category_pipeline(
        categories=["overview", "turbine_specs", "hub_height", "grid_export"],
        seed=_make_seed(),
        wf_id="42",
        config={},
        model_name="test-model",
        attempt_plan=[{"turn_length": 1, "temperature": 0.1, "max_tokens": 100}],
        dispatch=None,
        tk_agent=None,
        tk_tools=None,
        api_url="http://127.0.0.1:11434/v1",
        api_key="",
        verbose=False,
    )

    assert sequential_calls == ["overview", "turbine_specs", "hub_height", "grid_export"]
