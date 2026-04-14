"""TrajectoryKit dispatch wrapper — runs research for a single wind farm."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

from boundary_layer_research.prompt import build_prompt
from boundary_layer_research.schema import (
    WindFarmResearchReport,
    make_error_report,
    normalize_report,
)
from boundary_layer_research.seed import ResearchSeed, get_research_seed
from boundary_layer_research.store import save_report

logger = logging.getLogger(__name__)

_CONFIGS_DIR = Path(__file__).resolve().parent.parent.parent / "configs"
DEFAULT_CONFIG = _CONFIGS_DIR / "wind_farm_research.yaml"
LOCAL_CONFIG = _CONFIGS_DIR / "wind_farm_research_local.yaml"

# Recognised provider aliases → config file
PROVIDER_CONFIGS: dict[str, Path] = {
    "openrouter": DEFAULT_CONFIG,
    "cloud": DEFAULT_CONFIG,
    "local": LOCAL_CONFIG,
    "ollama": LOCAL_CONFIG,
    "vllm": LOCAL_CONFIG,
}


def resolve_config(
    provider: str | None = None,
    config_path: str | Path | None = None,
) -> Path:
    """Return the config file path to use.

    Priority: explicit *config_path* > *provider* alias > RESEARCH_LLM_PROVIDER env var > default (cloud).
    """
    if config_path:
        return Path(config_path)
    provider = provider or os.environ.get("RESEARCH_LLM_PROVIDER", "openrouter")
    resolved = PROVIDER_CONFIGS.get(provider.lower())
    if resolved is None:
        logger.warning("Unknown provider %r, falling back to default config", provider)
        return DEFAULT_CONFIG
    return resolved


def _load_config(config_path: str | Path | None = None) -> dict:
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.exists():
        logger.warning("Config %s not found, using defaults", path)
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _extract_json(text: str) -> dict:
    """Extract JSON object from model output, stripping markdown fences if present."""
    # Strip markdown code fences
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", text.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return json.loads(cleaned)


def _searxng_search(q: str, num_results: int = 10) -> str:
    """Search via a local SearXNG instance (Docker)."""
    import requests as _req

    base_url = os.environ.get("SEARXNG_URL", "http://localhost:8888")
    try:
        resp = _req.get(
            f"{base_url}/search",
            params={"q": q, "format": "json", "categories": "general,news", "language": "en"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])[:num_results]
        if not results:
            return f"No results found for query: {q}"
        formatted = f"Search Results for '{q}':\n\n"
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            link = r.get("url", "No link")
            snippet = r.get("content", "No snippet")
            formatted += f"{i}. {title}\n   URL: {link}\n   {snippet}\n\n"
        return formatted
    except Exception as exc:
        return f"SearXNG search error: {exc}"


def _ddg_search(q: str, num_results: int = 10) -> str:
    """Search via DuckDuckGo (free, no API key)."""
    from duckduckgo_search import DDGS

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(q, max_results=min(num_results, 10)))
        if not results:
            return f"No results found for query: {q}"
        formatted = f"Search Results for '{q}':\n\n"
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            link = r.get("href", "No link")
            snippet = r.get("body", "No snippet")
            formatted += f"{i}. {title}\n   URL: {link}\n   {snippet}\n\n"
        return formatted
    except Exception as exc:
        return f"DuckDuckGo search error: {exc}"


def _resolve_search_fn():
    """Pick the best available search backend.

    Priority: SERP_API_KEY (SerpAPI) → SEARXNG_URL (local SearXNG) → DuckDuckGo.
    Returns (function, label) or (None, None) if nothing is available.
    """
    if os.environ.get("SERP_API_KEY"):
        return None, "serpapi"  # keep trajectorykit's built-in implementation

    if os.environ.get("SEARXNG_URL") or os.environ.get("SEARXNG"):
        return _searxng_search, "SearXNG"

    # Check if SearXNG is running on common ports
    for port in (8888, 8080):
        try:
            import requests as _req
            resp = _req.get(f"http://localhost:{port}/search", params={"q": "test", "format": "json"}, timeout=2)
            if resp.ok:
                os.environ.setdefault("SEARXNG_URL", f"http://localhost:{port}")
                return _searxng_search, f"SearXNG (auto-detected localhost:{port})"
        except Exception:
            pass

    try:
        from duckduckgo_search import DDGS  # noqa: F401
        return _ddg_search, "DuckDuckGo"
    except ImportError:
        return None, None


def _fetch_webpage(url: str) -> str:
    """Fetch and extract main text content from a webpage URL."""
    import requests as _req

    try:
        resp = _req.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0 (compatible; BoundaryLayerResearch/1.0)"},
        )
        resp.raise_for_status()
    except Exception as exc:
        return f"Failed to fetch {url}: {exc}"

    try:
        import trafilatura
        text = trafilatura.extract(resp.text, include_links=True, include_tables=True)
        if not text:
            return f"Could not extract readable content from {url}"
        # Truncate to ~4000 chars to stay within context budget
        if len(text) > 4000:
            text = text[:4000] + "\n\n[...truncated]"
        return f"Content from {url}:\n\n{text}"
    except ImportError:
        # Fallback: basic HTML tag stripping
        text = re.sub(r"<[^>]+>", " ", resp.text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 4000:
            text = text[:4000] + "\n\n[...truncated]"
        return f"Content from {url}:\n\n{text}"


# OpenAI function-calling schema for the fetch_webpage tool
_FETCH_WEBPAGE_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "fetch_webpage",
        "description": (
            "Fetch and extract the main text content from a webpage URL. "
            "Use this after search_web to read the full content of promising pages — "
            "especially official developer sites, regulator databases, and 4C Offshore — "
            "to find specific numeric values (rotor diameter, hub height, MEC) that may "
            "not appear in search snippets."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The full URL of the webpage to fetch and extract text from.",
                }
            },
            "required": ["url"],
        },
    },
}


def _patch_tools(tk_tools, tk_agent=None) -> None:
    """Patch search_web backend and register fetch_webpage in TrajectoryKit's tool dispatch."""
    search_fn, label = _resolve_search_fn()

    # --- Register fetch_webpage in the TOOLS schema so the LLM knows about it ---
    if hasattr(tk_tools, "TOOLS") and isinstance(tk_tools.TOOLS, list):
        # Avoid duplicate registration on repeated calls
        existing_names = {t.get("function", {}).get("name") for t in tk_tools.TOOLS}
        if "fetch_webpage" not in existing_names:
            tk_tools.TOOLS.append(_FETCH_WEBPAGE_TOOL_SCHEMA)
            logger.info("Registered fetch_webpage tool in TOOLS schema")

    # --- Patch dispatch_tool_call to handle both search_web and fetch_webpage ---
    _original_dispatch = getattr(tk_tools, "dispatch_tool_call", None)

    def _patched_dispatch(tool_name, tool_args, **kwargs):
        if tool_name == "search_web" and search_fn is not None:
            return search_fn(**tool_args), None
        if tool_name == "fetch_webpage":
            url = tool_args.get("url", "")
            if not url:
                return "Error: 'url' parameter is required for fetch_webpage.", None
            return _fetch_webpage(url), None
        if _original_dispatch:
            return _original_dispatch(tool_name, tool_args, **kwargs)
        return f"Unknown tool: {tool_name}", None

    tk_tools.dispatch_tool_call = _patched_dispatch
    # tk_agent imports dispatch_tool_call at module level, so we must also patch
    # the agent module's local reference for the patched function to take effect.
    if tk_agent is not None:
        tk_agent.dispatch_tool_call = _patched_dispatch

    if search_fn:
        tk_tools.search_web = search_fn
        if hasattr(tk_tools, "TOOL_DISPATCH"):
            tk_tools.TOOL_DISPATCH["search_web"] = search_fn
        logger.info("Patched search_web → %s", label)
    elif label == "serpapi":
        logger.info("Using SerpAPI for search (SERP_API_KEY set)")
    else:
        logger.warning("No search backend available — search_web will fail")


def _maybe_save_trace(result: dict, wind_farm_id: str) -> str | None:
    """Persist TrajectoryKit trace artifacts when enabled.

    Controlled by env var RESEARCH_SAVE_TRACE (default: false).
    """
    enabled = os.environ.get("RESEARCH_SAVE_TRACE", "").strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return None

    trace = result.get("trace")
    if trace is None or not hasattr(trace, "save"):
        logger.warning("Trace saving enabled, but no trace object was returned for wind farm %s", wind_farm_id)
        return None

    try:
        path = trace.save()
    except Exception as exc:
        logger.warning("Failed to save trace for wind farm %s: %s", wind_farm_id, exc)
        return None

    logger.info("Saved TrajectoryKit trace for wind farm %s at %s", wind_farm_id, path)
    return str(path)


def run_research(
    wind_farm_id: int | str,
    *,
    provider: str | None = None,
    config_path: str | Path | None = None,
    verbose: bool = False,
    dry_run: bool = False,
    persist: bool = True,
) -> WindFarmResearchReport:
    """Run deep research for a single wind farm.

    Args:
        wind_farm_id: Database ID of the wind farm to research.
        provider: LLM provider alias — "openrouter"/"cloud" or "local"/"ollama"/"vllm".
                  When set, selects the matching config automatically.
                  Overridden if *config_path* is also given.
        config_path: Path to TrajectoryKit YAML config. Uses default if None.
        verbose: Pass verbose=True to TrajectoryKit dispatch.
        dry_run: If True, build the prompt but do not call TrajectoryKit.
        persist: If True, save the report to Supabase after research.

    Returns:
        A validated WindFarmResearchReport.
    """
    load_dotenv()
    resolved_config = resolve_config(provider=provider, config_path=config_path)
    config = _load_config(resolved_config)
    model_name = config.get("model", {}).get("name", os.environ.get("RESEARCH_MODEL", "trajectorykit-local"))
    wf_id = str(wind_farm_id)

    # --- Get seed ---
    seed = get_research_seed(wind_farm_id)
    if seed is None:
        return make_error_report(wf_id, f"Wind farm {wf_id} not found in database.", model_name)

    # --- Build prompt ---
    prompt = build_prompt(seed)

    if dry_run:
        logger.info("DRY RUN — prompt built for wind farm %s (%d chars)", seed.name, len(prompt))
        print(prompt)
        return make_error_report(wf_id, "Dry run — no research performed.", model_name)

    # --- Dispatch via TrajectoryKit ---
    try:
        import trajectorykit.config as tk_config  # type: ignore[import-untyped]
        import trajectorykit.agent as tk_agent  # type: ignore[import-untyped]
        import trajectorykit.tool_store as tk_tools  # type: ignore[import-untyped]
        from trajectorykit import dispatch  # type: ignore[import-untyped]

        turn_length = config.get("eval", {}).get("turn_length", 16)
        api_url = config.get("model", {}).get("api_url", "http://localhost:3030/v1")

        # Patch trajectorykit v0.1.0 config to use our model/endpoint
        tk_config.MODEL_NAME = model_name
        tk_config.VLLM_API_URL = api_url
        # Also patch the already-imported references in agent.py
        tk_agent.MODEL_NAME = model_name
        tk_agent.VLLM_API_URL = api_url

        # Inject Authorization header for cloud providers (OpenRouter, OpenAI)
        # by monkey-patching requests.post used by trajectorykit.agent
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        if api_key and "localhost" not in api_url:
            import requests as _requests
            _original_post = _requests.post

            def _authed_post(url, **kwargs):
                headers = kwargs.pop("headers", {}) or {}
                headers.setdefault("Authorization", f"Bearer {api_key}")
                return _original_post(url, headers=headers, **kwargs)

            tk_agent.requests.post = _authed_post  # type: ignore[attr-defined]
            logger.debug("Injected API key auth header for %s", api_url)

        # Patch tools: search_web → best backend, register fetch_webpage
        _patch_tools(tk_tools, tk_agent=tk_agent)

        logger.info(
            "Dispatching research for %s (id=%s) via TrajectoryKit [%s, model=%s]…",
            seed.name, wf_id, resolved_config.name, model_name,
        )

        result = dispatch(
            user_input=prompt,
            turn_length=turn_length,
            verbose=verbose,
        )
        _maybe_save_trace(result, wf_id)

        raw_response = result.get("final_response", "").strip()
        if not raw_response:
            return make_error_report(wf_id, "TrajectoryKit returned empty response.", model_name)

        parsed = _extract_json(raw_response)
        report = normalize_report(parsed, wf_id, model_name, seed=seed)

    except ImportError:
        return make_error_report(
            wf_id,
            "TrajectoryKit is not installed. Run: pip install trajectorykit",
            model_name,
        )
    except json.JSONDecodeError as exc:
        return make_error_report(
            wf_id,
            f"Failed to parse TrajectoryKit JSON output: {exc}",
            model_name,
        )
    except Exception as exc:
        return make_error_report(wf_id, f"Research failed: {exc}", model_name)

    # --- Persist ---
    if persist:
        try:
            save_report(report)
            logger.info("Report saved for wind farm %s", wf_id)
        except Exception as exc:
            logger.error("Failed to persist report for %s: %s", wf_id, exc)

    return report


def run_batch(
    ids: list[str] | None = None,
    *,
    limit: int = 10,
    offset: int = 0,
    provider: str | None = None,
    config_path: str | Path | None = None,
    verbose: bool = False,
    dry_run: bool = False,
    persist: bool = True,
    delay: float = 2.0,
    on_progress: callable | None = None,
) -> list[WindFarmResearchReport]:
    """Run research for multiple wind farms.

    Args:
        ids: Specific wind farm IDs. If None, fetches from DB using limit/offset.
        limit: Max wind farms to process when ids is None.
        offset: Offset for DB query when ids is None.
        provider: LLM provider alias — "openrouter"/"cloud" or "local"/"ollama"/"vllm".
        config_path: TrajectoryKit YAML config path.
        verbose: Enable verbose TrajectoryKit output.
        dry_run: Build prompts without calling TrajectoryKit.
        persist: Save reports to Supabase.
        delay: Seconds to wait between research calls (rate limiting).
        on_progress: Optional callback(index, total, report) for progress updates.

    Returns:
        List of WindFarmResearchReport instances.
    """
    from boundary_layer_research.seed import list_wind_farm_ids

    if ids is None:
        ids = list_wind_farm_ids(limit=limit, offset=offset)

    reports: list[WindFarmResearchReport] = []
    total = len(ids)

    for i, wf_id in enumerate(ids):
        logger.info("[%d/%d] Researching wind farm %s…", i + 1, total, wf_id)
        report = run_research(
            wf_id,
            provider=provider,
            config_path=config_path,
            verbose=verbose,
            dry_run=dry_run,
            persist=persist,
        )
        reports.append(report)

        if on_progress:
            on_progress(i, total, report)

        # Rate limiting between calls (skip after last)
        if not dry_run and i < total - 1 and delay > 0:
            time.sleep(delay)

    return reports
