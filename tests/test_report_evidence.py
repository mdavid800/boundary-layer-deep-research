from types import SimpleNamespace

import boundary_layer_research.runner as runner
from boundary_layer_research.runner import (
    _build_evidence,
    _extract_project_phrase,
    _has_required_web_verification,
    _make_duckduckgo_search,
    _maybe_save_trace,
    _parse_bing_html_results,
    _parse_duckduckgo_html_results,
    _results_look_relevant,
    _resolve_search_fn,
)
from boundary_layer_research.schema import ResearchEvidence, normalize_report


def test_normalize_report_includes_evidence_block():
    report = normalize_report(
        {
            "classification": "offshore_wind",
            "confidence": "high",
            "verification_summary": "Verified against authoritative sources.",
            "verified_fields": {"capacity_mw": 120.0},
            "source_urls": ["https://example.com/project"],
        },
        "42",
        model_name="test-model",
        evidence={
            "trace_path": "traces/trace_20260414_abc123.json",
            "trace_created_at": "2026-04-14T09:00:00",
            "tool_call_count": 7,
            "fetched_urls": [
                "https://example.com/project",
                "https://example.com/specs",
            ],
        },
    )

    assert report.evidence.trace_path == "traces/trace_20260414_abc123.json"
    assert report.evidence.trace_created_at == "2026-04-14T09:00:00"
    assert report.evidence.tool_call_count == 7
    assert report.evidence.fetched_urls == [
        "https://example.com/project",
        "https://example.com/specs",
    ]


def test_normalize_report_preserves_evidence_dataclass():
    evidence = ResearchEvidence(
        trace_path="traces/trace_20260414_preserved.json",
        trace_created_at="2026-04-14T10:00:00",
        tool_call_count=3,
        fetched_urls=["https://example.com/preserved"],
    )

    report = normalize_report(
        {
            "classification": "offshore_wind",
            "confidence": "medium",
            "verification_summary": "Structured result.",
        },
        "42",
        model_name="test-model",
        evidence=evidence,
    )

    assert report.evidence == evidence


def test_build_evidence_collects_recursive_fetch_urls():
    child_trace = SimpleNamespace(
        turns=[
            SimpleNamespace(
                tool_calls=[
                    SimpleNamespace(
                        tool_name="fetch_webpage",
                        tool_args={"url": "https://example.com/child"},
                        output="Content from https://example.com/child:\n\nchild page",
                        child_trace=None,
                    )
                ]
            )
        ],
        started_at="2026-04-14T09:30:00",
        total_tool_calls_recursive=1,
        total_tool_calls=1,
        compute_recursive_stats=lambda: None,
    )
    root_trace = SimpleNamespace(
        turns=[
            SimpleNamespace(
                tool_calls=[
                    SimpleNamespace(
                        tool_name="search_web",
                        tool_args={"q": "example"},
                        output="Search backend: DuckDuckGo HTML\nSearch Results for 'example':\n\n1. Example\n   URL: https://example.com\n   Example snippet",
                        child_trace=None,
                    ),
                    SimpleNamespace(
                        tool_name="fetch_webpage",
                        tool_args={"url": "https://example.com/root"},
                        output="Content from https://example.com/root:\n\nroot page",
                        child_trace=child_trace,
                    ),
                    SimpleNamespace(
                        tool_name="fetch_webpage",
                        tool_args={"url": "https://example.com/root"},
                        output="Failed to fetch https://example.com/root: 404",
                        child_trace=None,
                    ),
                ]
            )
        ],
        started_at="2026-04-14T09:00:00",
        total_tool_calls_recursive=4,
        total_tool_calls=3,
        compute_recursive_stats=lambda: None,
    )

    evidence = _build_evidence(
        {"trace": root_trace, "tool_calls": 3},
        "traces/trace_20260414_root.json",
    )

    assert evidence.trace_path == "traces/trace_20260414_root.json"
    assert evidence.trace_created_at == "2026-04-14T09:00:00"
    assert evidence.tool_call_count == 4
    assert evidence.fetched_urls == [
        "https://example.com/root",
        "https://example.com/child",
    ]


def test_has_required_web_verification_requires_search_and_fetch():
    trace_missing_fetch = SimpleNamespace(
        turns=[
            SimpleNamespace(
                tool_calls=[
                    SimpleNamespace(
                        tool_name="search_web",
                        tool_args={"q": "test"},
                        output="Search backend: DuckDuckGo HTML",
                        child_trace=None,
                    ),
                ]
            )
        ]
    )
    trace_with_one_fetch = SimpleNamespace(
        turns=[
            SimpleNamespace(
                tool_calls=[
                    SimpleNamespace(
                        tool_name="search_web",
                        tool_args={"q": "test"},
                        output="Search backend: DuckDuckGo HTML",
                        child_trace=None,
                    ),
                    SimpleNamespace(
                        tool_name="fetch_webpage",
                        tool_args={"url": "https://example.com"},
                        output="Content from https://example.com:\n\nExample page",
                        child_trace=None,
                    ),
                ]
            )
        ]
    )
    trace_with_two_fetches = SimpleNamespace(
        turns=[
            SimpleNamespace(
                tool_calls=[
                    SimpleNamespace(
                        tool_name="search_web",
                        tool_args={"q": "test"},
                        output="Search backend: DuckDuckGo HTML",
                        child_trace=None,
                    ),
                    SimpleNamespace(
                        tool_name="fetch_webpage",
                        tool_args={"url": "https://example.com"},
                        output="Content from https://example.com:\n\nExample page",
                        child_trace=None,
                    ),
                    SimpleNamespace(
                        tool_name="fetch_webpage",
                        tool_args={"url": "https://example.com/specs"},
                        output="Content from https://example.com/specs:\n\nSpecs page",
                        child_trace=None,
                    ),
                ]
            )
        ]
    )

    assert _has_required_web_verification(trace_missing_fetch) is False
    assert _has_required_web_verification(trace_with_one_fetch) is True
    assert _has_required_web_verification(trace_with_one_fetch, min_fetched_pages=2) is False
    assert _has_required_web_verification(trace_with_two_fetches, min_fetched_pages=2) is True


def test_parse_duckduckgo_html_results_skips_ads_and_dedupes():
    html = """
    <html><body>
      <div class="result results_links results_links_deep web-result">
        <a class="result__a" href="https://duckduckgo.com/y.js?ad_provider=test">Ad result</a>
        <div class="result__snippet">Sponsored</div>
      </div>
      <div class="result results_links results_links_deep web-result">
        <a class="result__a" href="https://www.beatricewind.com/">Home | beatricewind</a>
        <div class="result__snippet">Official project site.</div>
      </div>
      <div class="result results_links results_links_deep web-result">
        <a class="result__a" href="https://www.beatricewind.com/">Home | beatricewind</a>
        <div class="result__snippet">Duplicate result.</div>
      </div>
      <div class="result results_links results_links_deep web-result">
        <a class="result__a" href="https://www.sserenewables.com/offshore-wind/operational-wind-farms/beatrice/">Operational wind - Beatrice | SSE Renewables</a>
        <div class="result__snippet">Operational project page.</div>
      </div>
    </body></html>
    """

    results = _parse_duckduckgo_html_results(html, 5)

    assert results == [
        {
            "title": "Home | beatricewind",
            "url": "https://www.beatricewind.com/",
            "snippet": "Official project site.",
        },
        {
            "title": "Operational wind - Beatrice | SSE Renewables",
            "url": "https://www.sserenewables.com/offshore-wind/operational-wind-farms/beatrice/",
            "snippet": "Operational project page.",
        },
    ]


def test_parse_bing_html_results_decodes_redirects():
    html = """
    <html><body>
      <li class="b_algo">
        <h2>
          <a href="https://www.bing.com/ck/a?!&&u=a1aHR0cHM6Ly93d3cuYmVhdHJpY2V3aW5kLmNvbS8=&ntb=1">Home | beatricewind</a>
        </h2>
        <div class="b_caption"><p>Official project site.</p></div>
      </li>
      <li class="b_algo">
        <h2>
          <a href="https://www.bing.com/ck/a?!&&u=a1aHR0cHM6Ly93d3cuc3NlcmVuZXdhYmxlcy5jb20vb2Zmc2hvcmUtd2luZC9vcGVyYXRpb25hbC13aW5kLWZhcm1zL2JlYXRyaWNlLw==&ntb=1">Operational wind - Beatrice | SSE Renewables</a>
        </h2>
        <div class="b_caption"><p>Operational project page.</p></div>
      </li>
    </body></html>
    """

    results = _parse_bing_html_results(html, 5)

    assert results == [
        {
            "title": "Home | beatricewind",
            "url": "https://www.beatricewind.com/",
            "snippet": "Official project site.",
        },
        {
            "title": "Operational wind - Beatrice | SSE Renewables",
            "url": "https://www.sserenewables.com/offshore-wind/operational-wind-farms/beatrice/",
            "snippet": "Operational project page.",
        },
    ]


def test_extract_project_phrase_finds_offshore_wind_project_name():
    assert _extract_project_phrase(
        'Beatrice Offshore Wind Farm current status ownership capacity turbines foundation'
    ) == 'Beatrice Offshore Wind Farm'


def test_results_look_relevant_requires_offshore_wind_signals():
    assert _results_look_relevant(
        [
            {
                "title": "Home | beatricewind",
                "url": "https://www.beatricewind.com/",
                "snippet": "Operational offshore wind farm with 84 turbines and 588 MW capacity.",
            }
        ]
    ) is True
    assert _results_look_relevant(
        [
            {
                "title": "Nickname List for Beatrice and Beatrix - Nameberry",
                "url": "https://forum.nameberry.com/",
                "snippet": "Baby name discussion thread.",
            }
        ]
    ) is False


def test_make_duckduckgo_search_includes_fallback_warning(monkeypatch):
    monkeypatch.setattr(
        "boundary_layer_research.runner._ddg_search",
        lambda q, num_results=10, note=None: f"{note}|{q}|{num_results}",
    )

    search = _make_duckduckgo_search("Configured SearXNG is unavailable; using DuckDuckGo HTML fallback instead.")

    assert search("beatrice", 3) == (
        "Configured SearXNG is unavailable; using DuckDuckGo HTML fallback instead.|beatrice|3"
    )


def test_make_serpapi_search_formats_results(monkeypatch):
    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    monkeypatch.setattr(
        "boundary_layer_research.runner._search_serpapi_results",
        lambda q, num_results, api_key, config=None: [
            {
                "title": "Seagreen offshore wind farm",
                "url": "https://example.com/seagreen",
                "snippet": "Official project page.",
            }
        ],
    )

    search = runner._make_serpapi_search()
    result = search("seagreen", 5)

    assert result.startswith("Search backend: SerpAPI (google)")
    assert "https://example.com/seagreen" in result


def test_make_serpapi_search_falls_back_when_key_missing(monkeypatch):
    monkeypatch.delenv("RESEARCH_SERPAPI_API_KEY", raising=False)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    captured: dict[str, str | None] = {}

    def _fake_resolve(config=None, *, provider="auto", note=None):
        captured["note"] = note
        return (lambda q, num_results=10: f"fallback|{q}|{num_results}"), "DuckDuckGo HTML"

    monkeypatch.setattr("boundary_layer_research.runner._resolve_non_serp_search_fn", _fake_resolve)

    search = runner._make_serpapi_search({"search": {"provider": "serpapi"}})

    assert search("beatrice", 3) == "fallback|beatrice|3"
    assert captured["note"] is not None
    assert "api key is not configured" in captured["note"].lower()


def test_resolve_search_fn_falls_back_when_configured_searxng_is_down(monkeypatch):
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    monkeypatch.setenv("SEARXNG_URL", "http://localhost:8888")
    monkeypatch.setattr("boundary_layer_research.runner._searxng_is_available", lambda base_url: False)

    search_fn, label = _resolve_search_fn()

    assert label == "DuckDuckGo HTML"
    assert callable(search_fn)


def test_resolve_search_fn_prefers_serpapi_when_configured_key_env_is_set(monkeypatch):
    monkeypatch.delenv("RESEARCH_SERPAPI_API_KEY", raising=False)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    monkeypatch.setenv("CUSTOM_SERPAPI_KEY", "custom-key")
    sentinel = object()
    monkeypatch.setattr("boundary_layer_research.runner._make_serpapi_search", lambda config=None, note=None: sentinel)

    search_fn, label = _resolve_search_fn(
        {
            "search": {
                "provider": "serpapi",
                "serpapi": {"api_key_env": "CUSTOM_SERPAPI_KEY"},
            }
        }
    )

    assert search_fn is sentinel
    assert label == "SerpAPI (google)"


def test_resolve_search_fn_serpapi_without_key_uses_fallback(monkeypatch):
    monkeypatch.delenv("RESEARCH_SERPAPI_API_KEY", raising=False)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    sentinel = object()
    captured: dict[str, str | None] = {}

    def _fake_resolve(config=None, *, provider="auto", note=None):
        captured["note"] = note
        return sentinel, "DuckDuckGo HTML"

    monkeypatch.setattr("boundary_layer_research.runner._resolve_non_serp_search_fn", _fake_resolve)

    search_fn, label = _resolve_search_fn({"search": {"provider": "serpapi"}})

    assert search_fn is sentinel
    assert label == "DuckDuckGo HTML"
    assert captured["note"] is not None
    assert "no serpapi api key" in captured["note"].lower()


def test_maybe_save_trace_falls_back_to_utf8_export(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_SAVE_TRACE", "true")
    monkeypatch.setattr(runner, "_REPO_ROOT", tmp_path)

    import trajectorykit.tracing as tk_tracing

    monkeypatch.setattr(tk_tracing, "TRACES_DIR", str(tmp_path))

    class DummyTrace:
        trace_id = "abc123"

        def save(self):
            raise UnicodeEncodeError("charmap", "bad — output", 4, 5, "cannot encode")

        def to_dict(self):
            return {
                "trace_id": self.trace_id,
                "model": "test-model",
                "started_at": "2026-04-14T12:00:00",
                "duration_s": 0.1,
                "user_input": "test input",
                "final_response": "done",
                "turns": [],
                "total_turns": 0,
                "total_tool_calls": 0,
            }

    path = _maybe_save_trace({"trace": DummyTrace()}, "259")

    assert path is not None
    expected_dir = tmp_path / "artifacts" / "traces"
    assert path.startswith(str(expected_dir.relative_to(tmp_path)))
    assert expected_dir.joinpath(path.split("\\")[-1]).exists()
    assert expected_dir.joinpath(path.split("\\")[-1].replace(".json", ".html")).exists()
