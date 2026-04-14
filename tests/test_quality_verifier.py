from pathlib import Path
from types import SimpleNamespace

import pytest

from boundary_layer_research.runner import (
    _audit_report,
    _build_attempt_plan,
    _build_dispatch_kwargs,
    _ensure_ollama_ready,
    _normalize_request_roles,
    _override_agent_runtime,
    _resolve_model_name,
)
from boundary_layer_research.prompt import build_prompt
from boundary_layer_research.schema import normalize_report
from boundary_layer_research.seed import ResearchSeed, TurbineSpec


def _make_trace(*, searches: list[tuple[str, list[str]]] | None = None, fetched_urls: list[str] | None = None):
    tool_calls = []

    for query, urls in searches or []:
        lines = ["Search backend: DuckDuckGo HTML", f"Search Results for '{query}':", ""]
        for index, url in enumerate(urls, start=1):
            lines.extend(
                [
                    f"{index}. Result {index}",
                    f"   URL: {url}",
                    "   Example snippet",
                    "",
                ]
            )
        tool_calls.append(
            SimpleNamespace(
                tool_name="search_web",
                tool_args={"q": query},
                output="\n".join(lines).rstrip(),
                child_trace=None,
            )
        )

    for url in fetched_urls or []:
        tool_calls.append(
            SimpleNamespace(
                tool_name="fetch_webpage",
                tool_args={"url": url},
                output=f"Content from {url}:\n\nExample page",
                child_trace=None,
            )
        )

    return SimpleNamespace(turns=[SimpleNamespace(tool_calls=tool_calls)])


def test_build_prompt_omits_geometry_wkt():
    seed = ResearchSeed(
        id="42",
        name="Example Wind Farm",
        geometry_wkt="MULTIPOLYGON(((...)))",
        created_at="2026-04-14T00:00:00+00:00",
    )

    prompt = build_prompt(seed)

    assert "geometry_wkt" not in prompt
    assert "MULTIPOLYGON" not in prompt


def test_normalize_report_merges_field_and_development_sources_into_source_urls():
    report = normalize_report(
        {
            "classification": "offshore_wind",
            "confidence": "medium",
            "verification_summary": "Structured result.",
            "verified_fields": {"capacity_mw": 120.0},
            "field_sources": {"capacity_mw": ["https://example.com/capacity"]},
            "recent_developments": [
                {
                    "title": "Recent update",
                    "date": "2026-03-01",
                    "summary": "Recent development summary.",
                    "source_url": "https://example.com/news",
                }
            ],
            "source_urls": ["https://example.com/capacity", "https://example.com/overview"],
        },
        "42",
        model_name="test-model",
    )

    assert report.source_urls == [
        "https://example.com/capacity",
        "https://example.com/overview",
        "https://example.com/news",
    ]


def test_audit_report_flags_single_source_capacity():
    report = normalize_report(
        {
            "classification": "offshore_wind",
            "confidence": "high",
            "verification_summary": "Structured result.",
            "verified_fields": {"capacity_mw": 120.0},
            "field_sources": {"capacity_mw": ["https://example.com/capacity"]},
            "source_urls": ["https://example.com/capacity"],
        },
        "42",
        model_name="test-model",
    )
    trace = _make_trace(
        searches=[("Example Wind Farm capacity", ["https://example.com/capacity"])],
        fetched_urls=["https://example.com/capacity", "https://example.com/project"],
    )
    seed = ResearchSeed(id="42", name="Example Wind Farm")

    audit = _audit_report(report, trace, seed)

    assert any(
        finding.field == "capacity_mw" and "only 1 web source URL" in finding.description
        for finding in audit.blocking_findings
    )


def test_audit_report_requires_minimum_fetched_pages():
    report = normalize_report(
        {
            "classification": "offshore_wind",
            "confidence": "medium",
            "verification_summary": "Structured result.",
            "verified_fields": {"capacity_mw": 120.0},
            "field_sources": {"capacity_mw": ["https://example.com/capacity", "https://example.com/overview"]},
            "source_urls": ["https://example.com/capacity", "https://example.com/overview"],
        },
        "42",
        model_name="test-model",
    )
    trace = _make_trace(
        searches=[("Example Wind Farm capacity", ["https://example.com/capacity", "https://example.com/overview"])],
        fetched_urls=["https://example.com/capacity"],
    )
    seed = ResearchSeed(id="42", name="Example Wind Farm")

    audit = _audit_report(report, trace, seed, min_fetched_pages=2)

    assert any(
        finding.field == "classification" and "at least 2 fetched pages" in finding.description
        for finding in audit.blocking_findings
    )


def test_audit_report_requires_targeted_search_for_missing_hub_height():
    report = normalize_report(
        {
            "classification": "offshore_wind",
            "confidence": "medium",
            "verification_summary": "Structured result.",
            "verified_fields": {"turbine_model": "V164-10.0 MW"},
            "field_sources": {"turbine_model": ["https://example.com/v164"]},
            "source_urls": ["https://example.com/v164"],
        },
        "42",
        model_name="test-model",
    )
    seed = ResearchSeed(
        id="42",
        name="Example Offshore Wind Farm",
        turbine_specs=[TurbineSpec(turbine_type="V164-10.0 MW")],
    )

    generic_trace = _make_trace(
        searches=[("Example Offshore Wind Farm official website", ["https://example.com/project"])],
        fetched_urls=["https://example.com/project", "https://example.com/v164"],
    )
    targeted_trace = _make_trace(
        searches=[
            ("Example Offshore Wind Farm official website", ["https://example.com/project"]),
            ('"V164-10.0 MW" hub height specifications', ["https://example.com/v164"]),
        ],
        fetched_urls=["https://example.com/project", "https://example.com/v164"],
    )

    generic_audit = _audit_report(report, generic_trace, seed)
    targeted_audit = _audit_report(report, targeted_trace, seed)

    assert any(
        finding.field == "hub_height_m" and "no targeted search" in finding.description
        for finding in generic_audit.blocking_findings
    )
    assert not any(
        finding.field == "hub_height_m" and "no targeted search" in finding.description
        for finding in targeted_audit.blocking_findings
    )


def test_build_attempt_plan_prefers_experiment_settings():
    config = {
        "model_profiles": {
            "test-model": {
                "supports_reasoning_effort": True,
                "default_reasoning_effort": "high",
            }
        },
        "eval": {
            "max_attempts": 3,
            "attempt_turn_lengths": [16, 20],
            "attempt_temperatures": [1.0, 0.3],
            "attempt_max_tokens": [2000, 2400],
            "reasoning_effort": "medium",
        },
    }

    plan = _build_attempt_plan(config, "test-model", temperature=0.9, max_tokens=2100)

    assert [attempt["turn_length"] for attempt in plan] == [16, 20, 20]
    assert [attempt["temperature"] for attempt in plan] == [1.0, 0.3, 0.3]
    assert [attempt["max_tokens"] for attempt in plan] == [2000, 2400, 2400]
    assert [attempt["reasoning_effort"] for attempt in plan] == ["medium", "medium", "medium"]


def test_build_dispatch_kwargs_only_passes_reasoning_effort_when_supported():
    def dispatch_without_reasoning(*, user_input, turn_length, verbose, max_tokens, temperature):
        return {
            "user_input": user_input,
            "turn_length": turn_length,
            "verbose": verbose,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    def dispatch_with_reasoning(*, user_input, turn_length, verbose, max_tokens, temperature, reasoning_effort):
        return {
            "user_input": user_input,
            "turn_length": turn_length,
            "verbose": verbose,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
        }

    without_reasoning = _build_dispatch_kwargs(
        dispatch_without_reasoning,
        user_input="test",
        turn_length=8,
        verbose=False,
        max_tokens=1500,
        temperature=0.4,
        reasoning_effort="medium",
    )
    with_reasoning = _build_dispatch_kwargs(
        dispatch_with_reasoning,
        user_input="test",
        turn_length=8,
        verbose=False,
        max_tokens=1500,
        temperature=0.4,
        reasoning_effort="medium",
    )

    assert "reasoning_effort" not in without_reasoning
    assert with_reasoning["reasoning_effort"] == "medium"


def test_resolve_model_name_prefers_local_override_for_loopback_api(monkeypatch):
    monkeypatch.setenv("RESEARCH_LOCAL_MODEL", "gemma4:e4b")

    assert (
        _resolve_model_name({"model": {"name": "gemma4:26b", "api_url": "http://127.0.0.1:11434/v1"}})
        == "gemma4:e4b"
    )


def test_resolve_model_name_keeps_configured_model_over_global_env(monkeypatch):
    monkeypatch.setenv("RESEARCH_MODEL", "google/gemini-3.1-flash-lite-preview")

    assert (
        _resolve_model_name({"model": {"name": "gemma4:26b", "api_url": "http://127.0.0.1:11434/v1"}})
        == "gemma4:26b"
    )


def test_override_agent_runtime_skips_auth_injection_for_loopback_urls():
    original_requests = SimpleNamespace(post=object())
    tk_agent = SimpleNamespace(
        MODEL_NAME="old-model",
        VLLM_API_URL="https://example.com/v1",
        requests=original_requests,
    )

    with _override_agent_runtime(
        tk_agent,
        model_name="gemma4:26b",
        api_url="http://127.0.0.1:11434/v1",
        api_key="secret",
    ):
        assert tk_agent.MODEL_NAME == "gemma4:26b"
        assert tk_agent.VLLM_API_URL == "http://127.0.0.1:11434/v1"
        assert tk_agent.requests is original_requests

    assert tk_agent.MODEL_NAME == "old-model"
    assert tk_agent.VLLM_API_URL == "https://example.com/v1"
    assert tk_agent.requests is original_requests


def test_ensure_ollama_ready_requires_downloaded_model(monkeypatch):
    monkeypatch.setattr(
        "boundary_layer_research.runner._find_ollama_binary",
        lambda: Path(r"C:\Users\mdavi\AppData\Local\Programs\Ollama\ollama.exe"),
    )
    monkeypatch.setattr(
        "boundary_layer_research.runner._list_ollama_models",
        lambda api_url: ["gemma4:e4b"],
    )

    with pytest.raises(RuntimeError) as exc_info:
        _ensure_ollama_ready("gemma4:26b", "http://127.0.0.1:11434/v1")

    message = str(exc_info.value)
    assert "gemma4:26b" in message
    assert "gemma4:e4b" in message
    assert "RESEARCH_MODEL" in message


def test_ensure_ollama_ready_reports_install_help_when_local_api_is_unreachable(monkeypatch):
    def _raise_unreachable(api_url: str) -> list[str]:
        raise RuntimeError("connection refused")

    monkeypatch.setattr("boundary_layer_research.runner._find_ollama_binary", lambda: None)
    monkeypatch.setattr("boundary_layer_research.runner._list_ollama_models", _raise_unreachable)

    with pytest.raises(RuntimeError) as exc_info:
        _ensure_ollama_ready("gemma4:26b", "http://127.0.0.1:11434/v1")

    assert "install.ps1" in str(exc_info.value)


def test_normalize_request_roles_lowercases_nested_role_values():
    payload = {
        "messages": [
            {"role": "SYSTEM", "content": "You are helpful."},
            {"role": "USER", "content": "Hi"},
        ],
        "input": [{"role": "ASSISTANT", "content": "Hello"}],
    }

    normalized = _normalize_request_roles(payload)

    assert normalized["messages"][0]["role"] == "system"
    assert normalized["messages"][1]["role"] == "user"
    assert normalized["input"][0]["role"] == "assistant"


def test_override_agent_runtime_normalizes_openrouter_role_payloads():
    captured: dict[str, object] = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return {"ok": True}

    original_requests = SimpleNamespace(post=fake_post)
    tk_agent = SimpleNamespace(
        MODEL_NAME="old-model",
        VLLM_API_URL="https://example.com/v1",
        requests=original_requests,
    )

    with _override_agent_runtime(
        tk_agent,
        model_name="openai/gpt-5.4",
        api_url="https://openrouter.ai/api/v1",
        api_key="secret",
    ):
        tk_agent.requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            json={"input": [{"role": "SYSTEM", "content": "Hi"}]},
        )

    kwargs = captured["kwargs"]
    assert kwargs["headers"]["Authorization"] == "Bearer secret"
    assert kwargs["json"]["input"][0]["role"] == "system"
