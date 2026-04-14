"""TrajectoryKit dispatch wrapper — runs research for a single wind farm."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import base64
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import inspect
import json
import logging
import multiprocessing as mp
import os
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, unquote, urlparse

import yaml
from dotenv import load_dotenv

from boundary_layer_research.prompt import (
    CATEGORY_DEFINITIONS,
    CATEGORY_ORDER,
    build_category_prompt,
    build_synthesis_prompt,
)
from boundary_layer_research.schema import (
    DeepResearchIssue,
    ResearchEvidence,
    WindFarmResearchReport,
    make_error_report,
    normalize_report,
)
from boundary_layer_research.seed import get_research_seed
from boundary_layer_research.store import save_report

logger = logging.getLogger(__name__)

_CONFIGS_DIR = Path(__file__).resolve().parent.parent.parent / "configs"
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = _CONFIGS_DIR / "wind_farm_research.yaml"
LOCAL_CONFIG = _CONFIGS_DIR / "wind_farm_research_local.yaml"
_LOCAL_API_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
_OLLAMA_DEFAULT_PORT = 11434
_KEY_FIELD_COVERAGE_FIELDS = ("hub_height_m", "mec_mw", "turbine_rotor_diameter_m")
_MULTI_SOURCE_REQUIRED_FIELDS = {
    "capacity_mw",
    "mec_mw",
    "n_turbines",
    "stakeholders",
    "turbine_rated_power_mw",
    "turbine_rotor_diameter_m",
    "hub_height_m",
    "foundation_type",
    "fully_commissioned_date",
}
_TARGETED_SEARCH_FIELDS = {
    "hub_height_m": ("hub height", "hub-height"),
    "mec_mw": ("maximum export capacity", "export capacity", "mec"),
    "turbine_rotor_diameter_m": ("rotor diameter", "rotor"),
}
_FIELD_LABELS = {
    "capacity_mw": "capacity",
    "mec_mw": "maximum export capacity (MEC)",
    "n_turbines": "turbine count",
    "stakeholders": "stakeholders",
    "turbine_rated_power_mw": "turbine rated power",
    "turbine_rotor_diameter_m": "rotor diameter",
    "hub_height_m": "hub height",
    "foundation_type": "foundation type",
    "fully_commissioned_date": "fully commissioned date",
}
_VALID_SEARCH_PROVIDERS = {"auto", "serpapi", "searxng", "duckduckgo", "bing"}
_SEARCH_USER_AGENT = "Mozilla/5.0 (compatible; BoundaryLayerResearch/1.0)"


@dataclass
class QualityAuditFinding:
    code: str
    field: str
    description: str
    blocking: bool = True
    retry_guidance: str | None = None


@dataclass
class QualityAuditResult:
    findings: list[QualityAuditFinding] = field(default_factory=list)

    @property
    def blocking_findings(self) -> list[QualityAuditFinding]:
        return [finding for finding in self.findings if finding.blocking]

    @property
    def warning_findings(self) -> list[QualityAuditFinding]:
        return [finding for finding in self.findings if not finding.blocking]

    def needs_retry(self) -> bool:
        return bool(self.blocking_findings)


def _audit_score(audit: QualityAuditResult) -> tuple[int, int]:
    """Return a sortable quality score where fewer findings is better."""
    return (len(audit.blocking_findings), len(audit.warning_findings))


@dataclass
class PassArtifact:
    name: str
    report: WindFarmResearchReport
    trace: Any | None = None
    trace_path: str | None = None
    evidence: ResearchEvidence = field(default_factory=ResearchEvidence)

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


def _get_model_config(config: dict) -> dict[str, Any]:
    """Return the model section from config when present."""
    model_cfg = config.get("model")
    if isinstance(model_cfg, dict):
        return model_cfg
    return {}


def _get_search_config(config: dict | None) -> dict[str, Any]:
    """Return the search section from config when present."""
    if isinstance(config, dict):
        search_cfg = config.get("search")
        if isinstance(search_cfg, dict):
            return search_cfg
    return {}


def _get_serpapi_config(config: dict | None) -> dict[str, Any]:
    """Return the SerpAPI subsection from config when present."""
    serpapi_cfg = _get_search_config(config).get("serpapi")
    if isinstance(serpapi_cfg, dict):
        return serpapi_cfg
    return {}


def _append_search_note(note: str | None, extra: str | None) -> str | None:
    """Combine search warning notes into one trace-visible sentence."""
    parts = [
        value.strip()
        for value in (note, extra)
        if isinstance(value, str) and value.strip()
    ]
    if not parts:
        return None
    return " ".join(parts)


def _resolve_search_provider(config: dict | None = None) -> str:
    """Resolve the preferred search backend from config or environment."""
    configured = _get_search_config(config).get("provider")
    env_value = os.environ.get("RESEARCH_SEARCH_PROVIDER")

    for candidate in (configured, env_value):
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        normalized = candidate.strip().lower()
        if normalized in _VALID_SEARCH_PROVIDERS:
            return normalized
        logger.warning("Unknown search provider %r, falling back to auto", candidate)
        break
    return "auto"


def _resolve_searxng_url(config: dict | None = None) -> str | None:
    """Resolve the preferred SearXNG base URL from config or environment."""
    configured = _get_search_config(config).get("searxng_url")
    if isinstance(configured, str) and configured.strip():
        return configured.strip()

    env_value = os.environ.get("SEARXNG_URL")
    if isinstance(env_value, str) and env_value.strip():
        return env_value.strip()
    return None


def _resolve_serpapi_api_key(config: dict | None = None) -> str | None:
    """Resolve the SerpAPI key from configured env names without storing secrets in YAML."""
    env_names: list[str] = []
    configured_env_name = _get_serpapi_config(config).get("api_key_env")
    if isinstance(configured_env_name, str) and configured_env_name.strip():
        env_names.append(configured_env_name.strip())
    env_names.extend(["RESEARCH_SERPAPI_API_KEY", "SERPAPI_API_KEY", "SERP_API_KEY"])

    seen: set[str] = set()
    for env_name in env_names:
        normalized = env_name.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        value = os.environ.get(normalized)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _resolve_model_name(config: dict) -> str:
    """Resolve the active model name from config, with an explicit local-only override."""
    configured_name = _get_model_config(config).get("name")
    api_url = _resolve_api_url(config)
    local_env_name = os.environ.get("RESEARCH_LOCAL_MODEL")
    if _is_local_api_url(api_url) and isinstance(local_env_name, str) and local_env_name.strip():
        resolved = local_env_name.strip()
        if isinstance(configured_name, str) and configured_name.strip() and resolved != configured_name.strip():
            logger.info(
                "Overriding configured local model %s with RESEARCH_LOCAL_MODEL=%s",
                configured_name.strip(),
                resolved,
            )
        return resolved

    if isinstance(configured_name, str) and configured_name.strip():
        return configured_name.strip()

    env_name = os.environ.get("RESEARCH_MODEL")
    if isinstance(env_name, str) and env_name.strip():
        return env_name.strip()
    return "trajectorykit-local"


def _resolve_api_url(config: dict) -> str:
    """Resolve the model API URL from config."""
    api_url = _get_model_config(config).get("api_url")
    if isinstance(api_url, str) and api_url.strip():
        return api_url.strip()
    return "http://localhost:3030/v1"


def _is_local_api_url(api_url: str) -> bool:
    """Return True when the configured API URL points at a local loopback host."""
    hostname = urlparse(api_url).hostname or ""
    return hostname.lower() in _LOCAL_API_HOSTS


def _is_ollama_api_url(api_url: str) -> bool:
    """Return True when the configured API URL looks like an Ollama endpoint."""
    parsed = urlparse(api_url)
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return port == _OLLAMA_DEFAULT_PORT


def _ollama_base_url(api_url: str) -> str:
    """Strip the OpenAI-compatible /v1 suffix to reach Ollama's native endpoints."""
    return re.sub(r"/v1/?$", "", api_url.rstrip("/"))


def _normalize_role_value(value: object) -> object:
    """Normalize OpenAI-style role names to lowercase when TrajectoryKit emits uppercase variants."""
    if not isinstance(value, str):
        return value
    lowered = value.lower()
    if lowered in {"system", "user", "assistant", "tool", "developer"}:
        return lowered
    return value


def _normalize_request_roles(payload: object) -> object:
    """Recursively lowercase chat role values inside outgoing JSON payloads."""
    if isinstance(payload, dict):
        return {
            key: _normalize_role_value(value) if key == "role" else _normalize_request_roles(value)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [_normalize_request_roles(item) for item in payload]
    return payload


def _normalize_request_body_data(body: object) -> object:
    """Normalize JSON request bodies passed via requests.post(data=...)."""
    if isinstance(body, (dict, list)):
        return _normalize_request_roles(body)
    if isinstance(body, bytes):
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception:
            return body
        return json.dumps(_normalize_request_roles(parsed)).encode("utf-8")
    if isinstance(body, str):
        try:
            parsed = json.loads(body)
        except Exception:
            return body
        return json.dumps(_normalize_request_roles(parsed))
    return body


def _should_normalize_openai_payload(url: str) -> bool:
    """Return True for OpenAI-compatible cloud endpoints that expect lowercase role names."""
    hostname = (urlparse(url).hostname or "").lower()
    return hostname.endswith("openrouter.ai") or hostname.endswith("openai.com")


def _find_ollama_binary() -> Path | None:
    """Locate the Ollama CLI on Windows when it is installed."""
    binary = shutil.which("ollama")
    if binary:
        return Path(binary)

    for env_var, relative_parts in (
        ("LOCALAPPDATA", ("Programs", "Ollama", "ollama.exe")),
        ("ProgramFiles", ("Ollama", "ollama.exe")),
    ):
        base = os.environ.get(env_var)
        if not base:
            continue
        candidate = Path(base).joinpath(*relative_parts)
        if candidate.exists():
            return candidate
    return None


def _format_ollama_command(binary: Path | None, *args: str) -> str:
    """Render a user-facing Ollama command, including the full path when needed."""
    executable = str(binary) if binary is not None else "ollama"
    if " " in executable:
        executable = f'"{executable}"'
    return " ".join([executable, *args])


def _list_ollama_models(api_url: str) -> list[str]:
    """Return downloaded Ollama model tags from the configured endpoint."""
    import requests as _req

    response = _req.get(f"{_ollama_base_url(api_url)}/api/tags", timeout=15)
    response.raise_for_status()
    payload = response.json() or {}
    models = payload.get("models") or []
    if not isinstance(models, list):
        return []

    names: list[str] = []
    for model in models:
        if not isinstance(model, dict):
            continue
        name = model.get("name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def _ensure_ollama_ready(model_name: str, api_url: str) -> None:
    """Fail fast with actionable guidance when the configured Ollama model is unavailable."""
    binary = _find_ollama_binary()
    try:
        available_models = _list_ollama_models(api_url)
    except Exception as exc:
        if _is_local_api_url(api_url):
            if binary is None:
                raise RuntimeError(
                    "Ollama is not installed. Install it with `irm https://ollama.com/install.ps1 | iex` "
                    "or download https://ollama.com/download/OllamaSetup.exe, then start Ollama."
                ) from exc
            raise RuntimeError(
                f"Ollama is installed at {binary}, but the local API at {_ollama_base_url(api_url)} is not responding yet. "
                "Start Ollama and wait for the local server to become ready."
            ) from exc
        raise RuntimeError(
            f"The configured Ollama endpoint {_ollama_base_url(api_url)} is not responding. "
            f"Underlying error: {exc}"
        ) from exc

    if model_name in available_models:
        return

    available_text = ", ".join(sorted(available_models)[:8]) if available_models else "no models downloaded"
    pull_command = _format_ollama_command(binary, "pull", model_name)
    fallback_hint = ""
    if model_name == "gemma4:26b":
        fallback_hint = (
            " If 26B is too heavy for this laptop, download `gemma4:e4b` and set `RESEARCH_MODEL` "
            "to `gemma4:e4b` for that run."
        )
    raise RuntimeError(
        f"Ollama is running at {_ollama_base_url(api_url)}, but model {model_name!r} is not downloaded. "
        f"Run `{pull_command}` first. Available models: {available_text}.{fallback_hint}"
    )


def _extract_json(text: str) -> dict:
    """Extract JSON object from model output, stripping markdown fences if present."""
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", text.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return json.loads(cleaned)


def _format_search_results(
    q: str,
    results: list[dict[str, str]],
    *,
    backend_label: str,
    note: str | None = None,
) -> str:
    """Render structured search results into the string format TrajectoryKit expects."""
    lines = [f"Search backend: {backend_label}"]
    if note:
        lines.append(f"Warning: {note}")

    if not results:
        lines.append(f"No results found for query: {q}")
        return "\n".join(lines)

    formatted = f"\nSearch Results for '{q}':\n\n"
    for i, result in enumerate(results, 1):
        title = result.get("title", "No title")
        link = result.get("url", "No link")
        snippet = result.get("snippet", "No snippet")
        formatted += f"{i}. {title}\n   URL: {link}\n   {snippet}\n\n"
    lines.append(formatted.rstrip())
    return "\n".join(lines)


def _make_searxng_search(base_url: str, note: str | None = None) -> Callable[[str, int], str]:
    """Create a SearXNG-backed search function bound to a validated base URL."""
    normalized_base_url = base_url.rstrip("/")

    def _search(q: str, num_results: int = 10) -> str:
        """Search via a validated SearXNG instance."""
        import requests as _req

        try:
            resp = _req.get(
                f"{normalized_base_url}/search",
                params={"q": q, "format": "json", "categories": "general,news", "language": "en"},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
            results = [
                {
                    "title": r.get("title", "No title"),
                    "url": r.get("url", "No link"),
                    "snippet": r.get("content", "No snippet"),
                }
                for r in data.get("results", [])[:num_results]
            ]
            return _format_search_results(
                q,
                results,
                backend_label=f"SearXNG ({normalized_base_url})",
                note=note,
            )
        except Exception as exc:
            lines = [f"Search backend: SearXNG ({normalized_base_url})"]
            if note:
                lines.append(f"Warning: {note}")
            lines.append(f"SearXNG search error: {exc}")
            return "\n".join(lines)

    _search.__name__ = "_searxng_search"
    return _search


def _searxng_is_available(base_url: str) -> bool:
    """Return True when a configured SearXNG endpoint responds successfully."""
    import requests as _req

    try:
        resp = _req.get(
            f"{base_url.rstrip('/')}/search",
            params={"q": "test", "format": "json"},
            timeout=3,
        )
        if not resp.ok:
            return False
        resp.json()
        return True
    except Exception:
        return False


def _strip_duckduckgo_redirect(href: str) -> str:
    """Resolve DuckDuckGo redirect URLs back to the underlying destination."""
    parsed = urlparse(href)
    if "duckduckgo.com" not in parsed.netloc:
        return href

    query = parse_qs(parsed.query)
    for key in ("uddg", "u", "u3"):
        values = query.get(key)
        if values:
            return unquote(values[0])
    return href


def _strip_bing_redirect(href: str) -> str:
    """Resolve Bing tracking URLs back to the underlying destination when possible."""
    parsed = urlparse(href)
    if "bing.com" not in parsed.netloc:
        return href

    query = parse_qs(parsed.query)
    values = query.get("u")
    if not values:
        return href

    encoded = values[0]
    if encoded.startswith("a1"):
        encoded = encoded[2:]

    padding = "=" * (-len(encoded) % 4)
    try:
        decoded = base64.urlsafe_b64decode(encoded + padding).decode("utf-8")
        return decoded or href
    except Exception:
        return href


def _parse_duckduckgo_html_results(page: str, num_results: int) -> list[dict[str, str]]:
    """Extract non-ad search results from DuckDuckGo's HTML endpoint."""
    from lxml import html as lxml_html

    doc = lxml_html.fromstring(page)
    result_nodes = doc.xpath(
        "//div[contains(concat(' ', normalize-space(@class), ' '), ' result ') "
        "and .//a[contains(@class, 'result__a')]]"
    )

    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for node in result_nodes:
        href = node.xpath("string(.//a[contains(@class, 'result__a')][1]/@href)").strip()
        if not href:
            continue
        lowered_href = href.lower()
        if "duckduckgo.com/y.js" in lowered_href or "ad_provider=" in lowered_href or "ad_domain=" in lowered_href:
            continue

        clean_url = _strip_duckduckgo_redirect(href).strip()
        if not clean_url or clean_url in seen_urls:
            continue

        title = " ".join(
            node.xpath("string(.//a[contains(@class, 'result__a')][1])").split()
        )
        snippet = " ".join(
            node.xpath("string(.//*[contains(@class, 'result__snippet')][1])").split()
        )
        if not title:
            continue

        seen_urls.add(clean_url)
        results.append(
            {
                "title": title,
                "url": clean_url,
                "snippet": snippet or "No snippet",
            }
        )
        if len(results) >= num_results:
            break

    return results


def _parse_bing_html_results(page: str, num_results: int) -> list[dict[str, str]]:
    """Extract search results from Bing's public HTML results page."""
    from lxml import html as lxml_html

    doc = lxml_html.fromstring(page)
    result_nodes = doc.xpath(
        "//li[contains(concat(' ', normalize-space(@class), ' '), ' b_algo ')]"
    )

    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for node in result_nodes:
        href = node.xpath("string(.//h2[1]/a[1]/@href)").strip()
        if not href:
            continue

        clean_url = _strip_bing_redirect(href).strip()
        if not clean_url or clean_url in seen_urls:
            continue

        title = " ".join(node.xpath("string(.//h2[1])").split())
        snippet = " ".join(
            node.xpath("string((.//div[contains(@class, 'b_caption')]//p)[1])").split()
        )
        if not title:
            continue

        seen_urls.add(clean_url)
        results.append(
            {
                "title": title,
                "url": clean_url,
                "snippet": snippet or "No snippet",
            }
        )
        if len(results) >= num_results:
            break

    return results


def _extract_project_phrase(query: str) -> str | None:
    """Extract the likely project-name phrase from an offshore wind search query."""
    patterns = (
        r"([A-Za-z0-9&'()./\- ]+?\bOffshore Wind Farm\b)",
        r"([A-Za-z0-9&'()./\- ]+?\bOffshore Windfarm\b)",
        r"([A-Za-z0-9&'()./\- ]+?\bWind Farm\b)",
        r"([A-Za-z0-9&'()./\- ]+?\bWindfarm\b)",
    )
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            phrase = " ".join(match.group(1).replace('"', " ").split())
            return phrase.strip() or None
    return None


def _results_look_relevant(results: list[dict[str, str]]) -> bool:
    """Heuristic to detect whether search results are on-topic for offshore wind research."""
    keywords = ("offshore", "wind", "turbine", "renewable", "farm", "mw", "energy")
    for result in results[:3]:
        haystack = f"{result.get('title', '')} {result.get('snippet', '')}".lower()
        if sum(1 for keyword in keywords if keyword in haystack) >= 2:
            return True
    return False


def _resolve_serpapi_backend_label(config: dict | None = None) -> str:
    """Return a human-readable backend label for SerpAPI."""
    engine = _get_serpapi_config(config).get("engine") or "google"
    if isinstance(engine, str) and engine.strip():
        return f"SerpAPI ({engine.strip()})"
    return "SerpAPI"


def _parse_serpapi_results(payload: dict[str, Any], num_results: int) -> list[dict[str, str]]:
    """Extract normalized result rows from SerpAPI search payloads."""
    combined_results: list[dict[str, Any]] = []
    for key in ("organic_results", "news_results"):
        values = payload.get(key)
        if isinstance(values, list):
            combined_results.extend(value for value in values if isinstance(value, dict))

    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for row in combined_results:
        url = row.get("link") or row.get("url")
        title = row.get("title")
        if not isinstance(url, str) or not url.strip():
            continue
        if not isinstance(title, str) or not title.strip():
            continue

        clean_url = url.strip()
        if clean_url in seen_urls:
            continue

        snippet = row.get("snippet")
        if not isinstance(snippet, str) or not snippet.strip():
            highlights = row.get("snippet_highlighted_words")
            if isinstance(highlights, list):
                snippet = "; ".join(
                    value.strip()
                    for value in highlights
                    if isinstance(value, str) and value.strip()
                )
        if not isinstance(snippet, str) or not snippet.strip():
            snippet_parts = [
                value.strip()
                for value in (row.get("source"), row.get("date"))
                if isinstance(value, str) and value.strip()
            ]
            snippet = " | ".join(snippet_parts) if snippet_parts else "No snippet"

        seen_urls.add(clean_url)
        results.append(
            {
                "title": title.strip(),
                "url": clean_url,
                "snippet": snippet.strip(),
            }
        )
        if len(results) >= num_results:
            break

    return results


def _search_serpapi_results(
    query: str,
    num_results: int,
    *,
    api_key: str,
    config: dict | None = None,
) -> list[dict[str, str]]:
    """Execute a SerpAPI search and return normalized results."""
    import requests as _req

    serpapi_cfg = _get_serpapi_config(config)
    params: dict[str, Any] = {
        "engine": serpapi_cfg.get("engine") or "google",
        "q": query,
        "api_key": api_key,
        "num": min(max(int(num_results), 1), 10),
        "hl": serpapi_cfg.get("hl") or "en",
    }

    google_domain = serpapi_cfg.get("google_domain")
    if isinstance(google_domain, str) and google_domain.strip():
        params["google_domain"] = google_domain.strip()

    gl = serpapi_cfg.get("gl")
    if isinstance(gl, str) and gl.strip():
        params["gl"] = gl.strip()

    resp = _req.get(
        "https://serpapi.com/search.json",
        params=params,
        timeout=20,
        headers={"User-Agent": _SEARCH_USER_AGENT},
    )
    resp.raise_for_status()
    payload = resp.json()

    error = payload.get("error")
    if isinstance(error, str) and error.strip():
        raise RuntimeError(error.strip())

    return _parse_serpapi_results(payload, min(max(int(num_results), 1), 10))


def _search_bing_html(query: str, num_results: int) -> list[dict[str, str]]:
    """Execute a Bing HTML search and return parsed results."""
    import requests as _req

    resp = _req.get(
        "https://www.bing.com/search",
        params={"q": query},
        timeout=20,
        headers={"User-Agent": _SEARCH_USER_AGENT},
    )
    resp.raise_for_status()
    return _parse_bing_html_results(resp.text, min(num_results, 10))


def _bing_search(q: str, num_results: int = 10, note: str | None = None) -> str:
    """Search via Bing's public HTML endpoint as a secondary no-auth fallback."""
    try:
        results = _search_bing_html(q, num_results)
        search_note = note

        if not _results_look_relevant(results):
            project_phrase = _extract_project_phrase(q)
            if project_phrase:
                variants = [
                    f'"{project_phrase}" official website',
                    f'"{project_phrase}" offshore wind farm',
                    f'"{project_phrase}"',
                ]
                seen_variants = {q}
                for variant in variants:
                    if variant in seen_variants:
                        continue
                    seen_variants.add(variant)
                    variant_results = _search_bing_html(variant, num_results)
                    if _results_look_relevant(variant_results):
                        results = variant_results
                        normalization_note = (
                            f"Bing query was normalized to {variant!r} because the original results looked off-topic."
                        )
                        search_note = f"{note} {normalization_note}".strip() if note else normalization_note
                        break

        return _format_search_results(
            q,
            results,
            backend_label="Bing HTML",
            note=search_note,
        )
    except Exception as exc:
        lines = ["Search backend: Bing HTML"]
        if note:
            lines.append(f"Warning: {note}")
        lines.append(f"Bing search error: {exc}")
        return "\n".join(lines)


def _make_bing_search(note: str | None = None) -> Callable[[str, int], str]:
    """Create a Bing-backed search function with an optional trace-visible warning."""

    def _search(q: str, num_results: int = 10) -> str:
        return _bing_search(q, num_results, note=note)

    _search.__name__ = "_bing_search"
    return _search


def _ddg_search(q: str, num_results: int = 10, note: str | None = None) -> str:
    """Search via DuckDuckGo's HTML endpoint without requiring an extra client library."""
    import requests as _req

    try:
        resp = _req.post(
            "https://html.duckduckgo.com/html/",
            data={"q": q},
            timeout=20,
            headers={"User-Agent": _SEARCH_USER_AGENT},
        )
        resp.raise_for_status()
        results = _parse_duckduckgo_html_results(resp.text, min(num_results, 10))
        if results:
            return _format_search_results(
                q,
                results,
                backend_label="DuckDuckGo HTML",
                note=note,
            )

        fallback_note = "DuckDuckGo HTML returned no usable results; using Bing HTML fallback instead."
        if note:
            fallback_note = f"{note} {fallback_note}"
        return _bing_search(q, num_results, note=fallback_note)
    except Exception as exc:
        lines = ["Search backend: DuckDuckGo HTML"]
        if note:
            lines.append(f"Warning: {note}")
        lines.append(f"DuckDuckGo search error: {exc}")
        return "\n".join(lines)


def _make_duckduckgo_search(note: str | None = None) -> Callable[[str, int], str]:
    """Create a DuckDuckGo-backed search function with an optional trace-visible warning."""

    def _search(q: str, num_results: int = 10) -> str:
        return _ddg_search(q, num_results, note=note)

    _search.__name__ = "_ddg_search"
    return _search


def _resolve_non_serp_search_fn(
    config: dict | None = None,
    *,
    provider: str = "auto",
    note: str | None = None,
) -> tuple[Callable[[str, int], str], str]:
    """Resolve the best non-SerpAPI backend for this environment."""
    resolved_provider = provider.lower()
    if resolved_provider == "bing":
        return _make_bing_search(note), "Bing HTML"
    if resolved_provider == "duckduckgo":
        return _make_duckduckgo_search(note), "DuckDuckGo HTML"

    configured_searxng = _resolve_searxng_url(config)
    if configured_searxng:
        if _searxng_is_available(configured_searxng):
            return _make_searxng_search(configured_searxng, note=note), f"SearXNG ({configured_searxng})"
        warning = (
            f"Configured SearXNG is unavailable at {configured_searxng}; "
            "using DuckDuckGo HTML fallback instead."
        )
        logger.warning(warning)
        return _make_duckduckgo_search(_append_search_note(note, warning)), "DuckDuckGo HTML"

    for port in (8888, 8080):
        base_url = f"http://localhost:{port}"
        if _searxng_is_available(base_url):
            return _make_searxng_search(base_url, note=note), f"SearXNG (auto-detected localhost:{port})"

    fallback_message = "No live SearXNG instance detected; using DuckDuckGo HTML fallback."
    if resolved_provider == "searxng":
        logger.warning("Requested SearXNG search backend is unavailable; using DuckDuckGo HTML fallback instead.")
    return _make_duckduckgo_search(_append_search_note(note, fallback_message)), "DuckDuckGo HTML"


def _make_serpapi_search(config: dict | None = None, note: str | None = None) -> Callable[[str, int], str]:
    """Create a SerpAPI-backed search function with automatic non-auth fallback."""
    backend_label = _resolve_serpapi_backend_label(config)

    def _search(q: str, num_results: int = 10) -> str:
        api_key = _resolve_serpapi_api_key(config)
        if not api_key:
            warning = "SerpAPI API key is not configured; using the next available search fallback instead."
            logger.warning(warning)
            fallback_search, _ = _resolve_non_serp_search_fn(
                config,
                provider="auto",
                note=_append_search_note(note, warning),
            )
            return fallback_search(q, num_results)

        try:
            results = _search_serpapi_results(
                q,
                num_results,
                api_key=api_key,
                config=config,
            )
            search_note = note

            if not _results_look_relevant(results):
                project_phrase = _extract_project_phrase(q)
                if project_phrase:
                    variants = [
                        f'"{project_phrase}" official website',
                        f'"{project_phrase}" offshore wind farm',
                        f'"{project_phrase}"',
                    ]
                    seen_variants = {q}
                    for variant in variants:
                        if variant in seen_variants:
                            continue
                        seen_variants.add(variant)
                        variant_results = _search_serpapi_results(
                            variant,
                            num_results,
                            api_key=api_key,
                            config=config,
                        )
                        if _results_look_relevant(variant_results):
                            results = variant_results
                            normalization_note = (
                                f"SerpAPI query was normalized to {variant!r} because the original results looked off-topic."
                            )
                            search_note = _append_search_note(note, normalization_note)
                            break

            if results:
                return _format_search_results(
                    q,
                    results,
                    backend_label=backend_label,
                    note=search_note,
                )

            fallback_note = _append_search_note(
                note,
                "SerpAPI returned no usable results; using the next available search fallback instead.",
            )
        except Exception as exc:
            logger.warning("SerpAPI search failed for query %r: %s", q, exc)
            fallback_note = _append_search_note(
                note,
                f"SerpAPI search error: {exc}. Using the next available search fallback instead.",
            )

        fallback_search, _ = _resolve_non_serp_search_fn(
            config,
            provider="auto",
            note=fallback_note,
        )
        return fallback_search(q, num_results)

    _search.__name__ = "_serpapi_search"
    return _search


def _resolve_search_fn(config: dict | None = None):
    """Pick the best available search backend.

    Priority in auto mode: SerpAPI → SearXNG → DuckDuckGo/Bing.
    The `search.provider` config or `RESEARCH_SEARCH_PROVIDER` env var can force a specific backend.
    """
    provider = _resolve_search_provider(config)
    if provider == "serpapi":
        if _resolve_serpapi_api_key(config):
            return _make_serpapi_search(config), _resolve_serpapi_backend_label(config)
        warning = (
            "Search provider 'serpapi' was requested but no SerpAPI API key is configured; "
            "using the next available fallback instead."
        )
        logger.warning(warning)
        return _resolve_non_serp_search_fn(config, provider="auto", note=warning)

    if provider in {"searxng", "duckduckgo", "bing"}:
        return _resolve_non_serp_search_fn(config, provider=provider)

    if _resolve_serpapi_api_key(config):
        return _make_serpapi_search(config), _resolve_serpapi_backend_label(config)

    return _resolve_non_serp_search_fn(config, provider="auto")


def _resolve_temperature(config: dict, model_name: str) -> float:
    """Resolve temperature from the active model profile, falling back to defaults."""
    model_profiles = config.get("model_profiles")
    if isinstance(model_profiles, dict):
        profile = model_profiles.get(model_name)
        if isinstance(profile, dict):
            temperature = profile.get("default_temperature")
            if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
                return float(temperature)

    default_profile = config.get("default_profile")
    if isinstance(default_profile, dict):
        temperature = default_profile.get("default_temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            return float(temperature)

    return 0.7


def _resolve_model_profile(config: dict, model_name: str) -> dict[str, Any]:
    """Return the active model profile, falling back to the repo default profile."""
    model_profiles = config.get("model_profiles")
    if isinstance(model_profiles, dict):
        profile = model_profiles.get(model_name)
        if isinstance(profile, dict):
            return profile

    default_profile = config.get("default_profile")
    if isinstance(default_profile, dict):
        return default_profile
    return {}


def _coerce_positive_int(value: object) -> int | None:
    """Coerce positive integer config values while rejecting booleans and invalid input."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, float) and not isinstance(value, bool) and value.is_integer() and value > 0:
        return int(value)
    return None


def _coerce_float(value: object) -> float | None:
    """Coerce numeric config values while rejecting booleans."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _coerce_positive_int_list(value: object) -> list[int]:
    """Normalize a config list of positive integers."""
    if not isinstance(value, list):
        return []
    out: list[int] = []
    for item in value:
        normalized = _coerce_positive_int(item)
        if normalized is not None:
            out.append(normalized)
    return out


def _coerce_float_list(value: object) -> list[float]:
    """Normalize a config list of numeric values."""
    if not isinstance(value, list):
        return []
    out: list[float] = []
    for item in value:
        normalized = _coerce_float(item)
        if normalized is not None:
            out.append(normalized)
    return out


def _resolve_turn_length(config: dict) -> int:
    """Resolve the base turn budget from config."""
    eval_cfg = config.get("eval")
    if isinstance(eval_cfg, dict):
        turn_length = _coerce_positive_int(eval_cfg.get("turn_length"))
        if turn_length is not None:
            return turn_length
    return 16


def _resolve_max_tokens(config: dict) -> int:
    """Resolve max_tokens from config when provided, otherwise use TrajectoryKit defaults."""
    for section_name in ("eval", "model"):
        section = config.get(section_name)
        if not isinstance(section, dict):
            continue
        max_tokens = section.get("max_tokens")
        if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0:
            return max_tokens
        if (
            isinstance(max_tokens, float)
            and not isinstance(max_tokens, bool)
            and max_tokens.is_integer()
            and max_tokens > 0
        ):
            return int(max_tokens)
    return 2000


def _resolve_reasoning_effort(config: dict, model_name: str) -> str | None:
    """Resolve configured reasoning effort when the active model profile supports it."""
    profile = _resolve_model_profile(config, model_name)
    if not profile.get("supports_reasoning_effort"):
        return None

    eval_cfg = config.get("eval")
    if isinstance(eval_cfg, dict):
        value = eval_cfg.get("reasoning_effort")
        if isinstance(value, str) and value.strip():
            return value.strip()

    value = profile.get("default_reasoning_effort")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _resolve_max_attempts(config: dict) -> int:
    """Resolve how many research attempts the quality loop may use."""
    eval_cfg = config.get("eval")
    if isinstance(eval_cfg, dict):
        max_attempts = _coerce_positive_int(eval_cfg.get("max_attempts"))
        if max_attempts is not None:
            return max_attempts
    return 3


def _resolve_min_web_fetches(config: dict) -> int:
    """Resolve the minimum number of successful page fetches required for acceptance."""
    eval_cfg = config.get("eval")
    if isinstance(eval_cfg, dict):
        min_fetches = _coerce_positive_int(eval_cfg.get("min_web_fetches"))
        if min_fetches is not None:
            return min_fetches
    return 2


def _pick_attempt_value(values: list[int] | list[float], attempt_index: int, default: int | float) -> int | float:
    """Return the configured attempt-specific value or the supplied default."""
    if not values:
        return default
    if attempt_index < len(values):
        return values[attempt_index]
    return values[-1]


def _build_attempt_plan(
    config: dict,
    model_name: str,
    *,
    temperature: float,
    max_tokens: int,
) -> list[dict[str, int | float | str | None]]:
    """Build per-attempt dispatch settings so retries can use different budgets."""
    eval_cfg = config.get("eval") if isinstance(config.get("eval"), dict) else {}
    max_attempts = _resolve_max_attempts(config)
    base_turn_length = _resolve_turn_length(config)
    retry_turn_length = _coerce_positive_int(eval_cfg.get("retry_turn_length")) or base_turn_length
    retry_temperature = _coerce_float(eval_cfg.get("retry_temperature"))
    if retry_temperature is None:
        retry_temperature = min(temperature, 0.2)
    retry_max_tokens = _coerce_positive_int(eval_cfg.get("retry_max_tokens")) or max_tokens

    turn_lengths = _coerce_positive_int_list(eval_cfg.get("attempt_turn_lengths"))
    temperatures = _coerce_float_list(eval_cfg.get("attempt_temperatures"))
    max_token_values = _coerce_positive_int_list(eval_cfg.get("attempt_max_tokens"))
    reasoning_effort = _resolve_reasoning_effort(config, model_name)

    plan: list[dict[str, int | float | str | None]] = []
    for attempt_index in range(max_attempts):
        default_turn_length = base_turn_length if attempt_index == 0 else retry_turn_length
        default_temperature = temperature if attempt_index == 0 else retry_temperature
        default_max_tokens = max_tokens if attempt_index == 0 else retry_max_tokens
        plan.append(
            {
                "turn_length": int(_pick_attempt_value(turn_lengths, attempt_index, default_turn_length)),
                "temperature": float(_pick_attempt_value(temperatures, attempt_index, default_temperature)),
                "max_tokens": int(_pick_attempt_value(max_token_values, attempt_index, default_max_tokens)),
                "reasoning_effort": reasoning_effort,
            }
        )
    return plan


def _build_dispatch_kwargs(
    dispatch_fn: Callable[..., Any],
    *,
    user_input: str,
    turn_length: int,
    verbose: bool,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Build dispatch kwargs while passing through only parameters TrajectoryKit exposes."""
    kwargs: dict[str, Any] = {
        "user_input": user_input,
        "turn_length": turn_length,
        "verbose": verbose,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    if reasoning_effort:
        signature = inspect.signature(dispatch_fn)
        if "reasoning_effort" in signature.parameters:
            kwargs["reasoning_effort"] = reasoning_effort
        else:
            logger.debug(
                "Configured reasoning_effort=%s but trajectorykit.dispatch() does not expose that parameter yet.",
                reasoning_effort,
            )

    return kwargs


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
        if len(text) > 4000:
            text = text[:4000] + "\n\n[...truncated]"
        return f"Content from {url}:\n\n{text}"
    except ImportError:
        text = re.sub(r"<[^>]+>", " ", resp.text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 4000:
            text = text[:4000] + "\n\n[...truncated]"
        return f"Content from {url}:\n\n{text}"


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


class _RequestsProxy:
    """Proxy requests.post for TrajectoryKit agent calls without affecting other modules."""

    def __init__(self, base_module: Any, post: Callable[..., Any]) -> None:
        self._base_module = base_module
        self.post = post

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_module, name)


@contextmanager
def _override_agent_runtime(
    tk_agent,
    *,
    model_name: str,
    api_url: str,
    api_key: str,
) -> Iterator[None]:
    """Temporarily point TrajectoryKit's agent loop at this repo's configured model."""
    original_model_name = tk_agent.MODEL_NAME
    original_api_url = tk_agent.VLLM_API_URL
    original_requests = tk_agent.requests

    tk_agent.MODEL_NAME = model_name
    tk_agent.VLLM_API_URL = api_url

    if not _is_local_api_url(api_url):
        original_post = original_requests.post

        def _authed_post(url, **kwargs):
            headers = kwargs.pop("headers", {}) or {}
            if api_key:
                headers.setdefault("Authorization", f"Bearer {api_key}")

            if _should_normalize_openai_payload(url):
                if "json" in kwargs:
                    kwargs["json"] = _normalize_request_roles(kwargs["json"])
                elif "data" in kwargs:
                    kwargs["data"] = _normalize_request_body_data(kwargs["data"])

            return original_post(url, headers=headers, **kwargs)

        tk_agent.requests = _RequestsProxy(original_requests, _authed_post)
        if api_key:
            logger.debug("Injected API key auth header for %s", api_url)

    try:
        yield
    finally:
        tk_agent.MODEL_NAME = original_model_name
        tk_agent.VLLM_API_URL = original_api_url
        tk_agent.requests = original_requests


@contextmanager
def _patch_custom_tools(tk_tools, tk_agent=None, config: dict | None = None) -> Iterator[None]:
    """Register repo-specific tool behavior for a single TrajectoryKit dispatch."""
    search_fn, label = _resolve_search_fn(config)
    tools = getattr(tk_tools, "TOOLS", None)
    original_tools = list(tools) if isinstance(tools, list) else None
    original_dispatch = getattr(tk_tools, "dispatch_tool_call", None)
    original_search_web = getattr(tk_tools, "search_web", None)
    original_agent_dispatch = getattr(tk_agent, "dispatch_tool_call", None) if tk_agent is not None else None

    if isinstance(tools, list):
        existing_names = {
            tool.get("function", {}).get("name")
            for tool in tools
            if isinstance(tool, dict)
        }
        if "fetch_webpage" not in existing_names:
            tools.append(_FETCH_WEBPAGE_TOOL_SCHEMA)
            logger.info("Registered fetch_webpage tool in TOOLS schema")

    if search_fn:
        tk_tools.search_web = search_fn
        logger.info("Overrode search_web -> %s", label)
    else:
        logger.warning("No search backend available — search_web will fail")

    def _patched_dispatch(tool_name, tool_args, **kwargs):
        if tool_name == "fetch_webpage":
            url = tool_args.get("url", "")
            if not url:
                return "Error: 'url' parameter is required for fetch_webpage.", None
            return _fetch_webpage(url), None
        if original_dispatch:
            return original_dispatch(tool_name, tool_args, **kwargs)
        return f"Unknown tool: {tool_name}", None

    tk_tools.dispatch_tool_call = _patched_dispatch
    if tk_agent is not None:
        tk_agent.dispatch_tool_call = _patched_dispatch

    try:
        yield
    finally:
        if original_tools is not None and isinstance(getattr(tk_tools, "TOOLS", None), list):
            tk_tools.TOOLS[:] = original_tools
        if original_dispatch is not None:
            tk_tools.dispatch_tool_call = original_dispatch
        if original_search_web is not None:
            tk_tools.search_web = original_search_web
        if tk_agent is not None and original_agent_dispatch is not None:
            tk_agent.dispatch_tool_call = original_agent_dispatch


def _iter_tool_calls(trace) -> Iterator[object]:
    turns = getattr(trace, "turns", None)
    if not isinstance(turns, list):
        return

    for turn in turns:
        tool_calls = getattr(turn, "tool_calls", None)
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            yield tool_call
            child_trace = getattr(tool_call, "child_trace", None)
            if child_trace is not None:
                yield from _iter_tool_calls(child_trace)


def _collect_tool_counts(trace) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tool_call in _iter_tool_calls(trace):
        tool_name = getattr(tool_call, "tool_name", None)
        if not isinstance(tool_name, str) or not tool_name:
            continue
        counts[tool_name] = counts.get(tool_name, 0) + 1
    return counts


def _get_tool_arg(tool_call, key: str) -> Any | None:
    """Read a tool argument from either a dict-backed or object-backed tool call."""
    tool_args = getattr(tool_call, "tool_args", None)
    if isinstance(tool_args, dict):
        return tool_args.get(key)
    return getattr(tool_args, key, None)


def _collect_fetched_urls(trace) -> list[str]:
    seen: set[str] = set()
    fetched_urls: list[str] = []

    for tool_call in _iter_tool_calls(trace):
        if getattr(tool_call, "tool_name", None) != "fetch_webpage":
            continue
        output = getattr(tool_call, "output", None)
        if not isinstance(output, str) or not output.startswith("Content from "):
            continue
        url = _get_tool_arg(tool_call, "url")
        if not isinstance(url, str):
            continue
        clean_url = url.strip()
        if clean_url and clean_url not in seen:
            seen.add(clean_url)
            fetched_urls.append(clean_url)

    return fetched_urls


def _has_required_web_verification(trace, *, min_fetched_pages: int = 1) -> bool:
    """Require real web verification before accepting a research report."""
    counts = _collect_tool_counts(trace)
    return counts.get("search_web", 0) > 0 and len(_collect_fetched_urls(trace)) >= min_fetched_pages


def _default_trace_dir() -> Path:
    """Return the default repository-local directory for trace artifacts."""
    return _REPO_ROOT / "artifacts" / "traces"


def _resolve_trace_dir() -> Path:
    """Resolve the directory where saved traces should be written."""
    configured = os.environ.get("RESEARCH_TRACE_DIR", "").strip()
    if not configured:
        return _default_trace_dir()

    path = Path(configured)
    if path.is_absolute():
        return path
    return (_REPO_ROOT / path).resolve()


@contextmanager
def _override_trace_dir(trace_dir: Path):
    """Temporarily point TrajectoryKit's trace output at the requested directory."""
    import trajectorykit.tracing as tk_tracing  # type: ignore[import-untyped]

    had_attr = hasattr(tk_tracing, "TRACES_DIR")
    original = getattr(tk_tracing, "TRACES_DIR", None)
    tk_tracing.TRACES_DIR = str(trace_dir)
    try:
        yield tk_tracing
    finally:
        if had_attr:
            tk_tracing.TRACES_DIR = original
        else:
            delattr(tk_tracing, "TRACES_DIR")


def _normalize_trace_path(path: str | Path, trace_dir: Path) -> str:
    """Store trace paths relative to the repository when possible."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = trace_dir / candidate
    candidate = candidate.resolve()
    try:
        return str(candidate.relative_to(_REPO_ROOT))
    except ValueError:
        return str(candidate)


def _make_retry_prompt(
    *,
    trace=None,
    report: WindFarmResearchReport | None = None,
    seed=None,
    min_fetched_pages: int = 2,
) -> str:
    """Strengthen the prompt when an earlier attempt skipped required retrieval."""
    fetched_urls = _collect_fetched_urls(trace) if trace is not None else []
    search_queries = _collect_search_queries(trace) if trace is not None else []
    remaining_fetches = max(min_fetched_pages - len(fetched_urls), 1)
    lines = [
        "IMPORTANT: Your previous attempt was rejected because it did not complete the required web verification plan.",
        "",
        f"You completed {len(fetched_urls)} successful fetch_webpage call(s), but the minimum is {min_fetched_pages}.",
        "You MUST call `search_web` and `fetch_webpage` again before returning JSON.",
    ]

    if fetched_urls:
        lines.append(f"Fetched so far: {', '.join(fetched_urls)}")
    if search_queries:
        recent_queries = "; ".join(search_queries[-3:])
        lines.append(f"Recent search queries: {recent_queries}")

    lines.extend(
        [
            "",
            "Before returning JSON, do this:",
            "1. Use `search_web` to find additional authoritative pages you have not fetched yet.",
            (
                f"2. Call `fetch_webpage` on at least {remaining_fetches} additional relevant page(s) so the total "
                f"number of successful fetches reaches {min_fetched_pages}."
            ),
            "3. Make sure at least one fetched page is official and another is OEM/regulator/independent when available.",
            "4. If tools fail, do not answer from memory or from the seed record alone. Leave unverifiable fields as null.",
            "5. Any answer without the required tool use will be rejected again.",
        ]
    )

    if report is not None:
        under_cited_fields = [
            field_name
            for field_name in _MULTI_SOURCE_REQUIRED_FIELDS
            if (getattr(report.verified_fields, field_name) if field_name != "stakeholders" else report.verified_fields.stakeholders)
            and len(_collect_web_sources_for_field(report, field_name)) < 2
        ]
        if under_cited_fields:
            lines.append("")
            lines.append(
                "Focus your extra retrieval on these under-cited fields: "
                + ", ".join(_humanize_field_name(field_name) for field_name in sorted(under_cited_fields))
                + "."
            )

    if seed is not None:
        lines.append(
            "Also prioritize turbine specification searches for hub height, rotor diameter, and MEC whenever those fields are missing or weakly sourced."
        )

    return "\n".join(lines)


def _humanize_field_name(field_name: str) -> str:
    """Render internal field names into readable audit messages."""
    return _FIELD_LABELS.get(field_name, field_name.replace("_", " "))


def _is_web_url(value: str) -> bool:
    """Return True for HTTP(S) URLs."""
    lowered = value.strip().lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def _normalize_url_key(url: str) -> str:
    """Normalize URLs for loose consistency checks against trace evidence."""
    cleaned = url.strip()
    if not _is_web_url(cleaned):
        return ""

    parsed = urlparse(cleaned)
    path = parsed.path.rstrip("/") or "/"
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}"


def _dedupe_web_urls(urls: list[str]) -> list[str]:
    """Deduplicate web URLs while preserving their original order."""
    seen: set[str] = set()
    out: list[str] = []
    for url in urls:
        key = _normalize_url_key(url)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(url.strip())
    return out


def _collect_web_sources_for_field(report: WindFarmResearchReport, field_name: str) -> list[str]:
    """Return the web-backed source URLs recorded for a specific field."""
    entry = report.field_sources.get(field_name)
    if entry is None:
        return []
    return _dedupe_web_urls([source for source in entry.sources if isinstance(source, str) and _is_web_url(source)])


def _collect_search_queries(trace) -> list[str]:
    """Collect the search queries the agent actually issued during this trace."""
    queries: list[str] = []
    for tool_call in _iter_tool_calls(trace):
        if getattr(tool_call, "tool_name", None) != "search_web":
            continue
        query = _get_tool_arg(tool_call, "q")
        if isinstance(query, str) and query.strip():
            queries.append(" ".join(query.split()))
    return queries


def _collect_search_result_urls(trace) -> list[str]:
    """Collect URLs that appeared in search result tool output."""
    seen: set[str] = set()
    urls: list[str] = []

    for tool_call in _iter_tool_calls(trace):
        if getattr(tool_call, "tool_name", None) != "search_web":
            continue
        output = getattr(tool_call, "output", None)
        if not isinstance(output, str):
            continue
        for match in re.finditer(r"^\s*URL:\s*(\S+)", output, flags=re.MULTILINE):
            url = match.group(1).strip()
            key = _normalize_url_key(url)
            if not key or key in seen:
                continue
            seen.add(key)
            urls.append(url)

    return urls


def _search_context_tokens(report: WindFarmResearchReport, seed) -> set[str]:
    """Build the project/model tokens that indicate a field-specific search was targeted."""
    tokens: set[str] = set()
    seed_name = getattr(seed, "name", None)
    if isinstance(seed_name, str):
        tokens.update(
            token
            for token in re.findall(r"[a-z0-9]+", seed_name.lower())
            if len(token) > 2 and token not in {"offshore", "wind", "farm", "project", "phase"}
        )

    turbine_model = report.verified_fields.turbine_model
    if turbine_model is None:
        turbine_specs = getattr(seed, "turbine_specs", None)
        if isinstance(turbine_specs, list) and turbine_specs:
            turbine_model = getattr(turbine_specs[0], "turbine_type", None)

    if isinstance(turbine_model, str):
        tokens.update(token for token in re.findall(r"[a-z0-9]+", turbine_model.lower()) if len(token) > 1)

    return tokens


def _has_targeted_search(trace, field_name: str, report: WindFarmResearchReport, seed) -> bool:
    """Return True when trace queries show a deliberate search for the specified field."""
    keywords = _TARGETED_SEARCH_FIELDS.get(field_name)
    if not keywords:
        return True

    context_tokens = _search_context_tokens(report, seed)
    for query in _collect_search_queries(trace):
        lowered = query.lower()
        if not any(keyword in lowered for keyword in keywords):
            continue
        if not context_tokens or any(token in lowered for token in context_tokens):
            return True
    return False


def _make_field_retry_guidance(field_name: str, report: WindFarmResearchReport, seed) -> str:
    """Generate targeted retry guidance for the verifier's most common failure modes."""
    project_name = getattr(seed, "name", "the wind farm")
    turbine_model = report.verified_fields.turbine_model
    if turbine_model is None:
        turbine_specs = getattr(seed, "turbine_specs", None)
        if isinstance(turbine_specs, list) and turbine_specs:
            turbine_model = getattr(turbine_specs[0], "turbine_type", None)

    if field_name == "hub_height_m":
        queries = [f'"{project_name}" hub height metres']
        if isinstance(turbine_model, str) and turbine_model.strip():
            queries.insert(0, f'"{turbine_model}" hub height specifications')
        return (
            "Search specifically for hub height and fetch an OEM or official specification page. "
            f"Suggested queries: {', '.join(queries)}."
        )
    if field_name == "mec_mw":
        return (
            "Search specifically for maximum export capacity and fetch grid/regulator or planning sources. "
            f'Suggested queries: "{project_name}" MEC, "{project_name}" "maximum export capacity".'
        )
    if field_name == "turbine_rotor_diameter_m":
        queries = [f'"{project_name}" rotor diameter']
        if isinstance(turbine_model, str) and turbine_model.strip():
            queries.insert(0, f'"{turbine_model}" rotor diameter specifications')
        return (
            "Search specifically for rotor diameter and fetch an OEM specification or authoritative project page. "
            f"Suggested queries: {', '.join(queries)}."
        )
    if field_name == "stakeholders":
        return (
            "Use a recent ownership/equity search and fetch the project owner page plus an independent recent source. "
            f'Suggested queries: "{project_name}" current owner equity, "{project_name}" acquisition stake.'
        )
    return (
        f"Gather at least two web-backed sources for {_humanize_field_name(field_name)} "
        "and fetch the most authoritative page."
    )


def _is_recent_development_date(value: str | None) -> bool:
    """Return True when a recent-development date is within the last 24 months."""
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed >= datetime.now(timezone.utc) - timedelta(days=730)


def _audit_report(
    report: WindFarmResearchReport,
    trace,
    seed,
    *,
    min_fetched_pages: int = 2,
) -> QualityAuditResult:
    """Audit a generated report for source sufficiency, recency, and trace consistency."""
    audit = QualityAuditResult()
    fetched_urls = _collect_fetched_urls(trace)
    trace_url_keys = {
        _normalize_url_key(url)
        for url in [*fetched_urls, *_collect_search_result_urls(trace)]
        if isinstance(url, str)
    }
    trace_url_keys.discard("")

    if len(fetched_urls) < min_fetched_pages:
        audit.findings.append(
            QualityAuditFinding(
                code="low_confidence",
                field="classification",
                description=(
                    f"Only {len(fetched_urls)} successful webpage fetches were captured, but the verifier requires "
                    f"at least {min_fetched_pages} fetched pages."
                ),
                retry_guidance=(
                    f"Fetch at least {max(min_fetched_pages - len(fetched_urls), 1)} additional authoritative page(s), "
                    "including one official and one OEM/regulator/independent page when available."
                ),
            )
        )

    for field_name, value in vars(report.verified_fields).items():
        has_value = bool(value) if field_name == "stakeholders" else value is not None
        web_sources = _collect_web_sources_for_field(report, field_name)

        if has_value and not web_sources:
            audit.findings.append(
                QualityAuditFinding(
                    code="low_confidence",
                    field=field_name,
                    description=(
                        f"{_humanize_field_name(field_name).capitalize()} has a value but no web-backed source URLs. "
                        "If it cannot be supported by search/fetch evidence, leave it null."
                    ),
                    retry_guidance=_make_field_retry_guidance(field_name, report, seed),
                )
            )
            continue

        if has_value and field_name in _MULTI_SOURCE_REQUIRED_FIELDS and len(web_sources) < 2:
            audit.findings.append(
                QualityAuditFinding(
                    code="low_confidence",
                    field=field_name,
                    description=(
                        f"{_humanize_field_name(field_name).capitalize()} has only {len(web_sources)} web source URL. "
                        "Key claims should be corroborated by at least two URLs when possible."
                    ),
                    retry_guidance=_make_field_retry_guidance(field_name, report, seed),
                )
            )

        for url in web_sources:
            url_key = _normalize_url_key(url)
            if trace_url_keys and url_key not in trace_url_keys:
                audit.findings.append(
                    QualityAuditFinding(
                        code="low_confidence",
                        field=field_name,
                        description=(
                            f"{_humanize_field_name(field_name).capitalize()} cites {url}, but that URL was not observed "
                            "in this run's search results or fetched pages."
                        ),
                        blocking=False,
                    )
                )

        if not has_value and field_name in _TARGETED_SEARCH_FIELDS and not _has_targeted_search(trace, field_name, report, seed):
            audit.findings.append(
                QualityAuditFinding(
                    code="missing_value",
                    field=field_name,
                    description=(
                        f"{_humanize_field_name(field_name).capitalize()} remains unverified and no targeted search "
                        "for that field was observed in the trace."
                    ),
                    retry_guidance=_make_field_retry_guidance(field_name, report, seed),
                )
            )

    if report.recent_developments and not any(_is_recent_development_date(item.date) for item in report.recent_developments):
        audit.findings.append(
            QualityAuditFinding(
                code="low_confidence",
                field="recent_developments",
                description="Recent developments were returned, but none are dated within the last 24 months.",
                blocking=False,
                retry_guidance="Refresh recent_developments using sources from the last 24 months.",
            )
        )

    return audit


def _make_audit_retry_prompt(report: WindFarmResearchReport, audit: QualityAuditResult, seed) -> str:
    """Strengthen the prompt when the quality verifier finds weak citation coverage."""
    lines = [
        "IMPORTANT: Your previous draft was rejected by the post-generation quality verifier.",
        "",
        "Fix these blocking verification problems before returning JSON:",
    ]

    for finding in audit.blocking_findings:
        lines.append(f"- {finding.field}: {finding.description}")
        if finding.retry_guidance:
            lines.append(f"  {finding.retry_guidance}")

    if audit.warning_findings:
        lines.append("")
        lines.append("Also improve these non-blocking issues if possible:")
        for finding in audit.warning_findings:
            lines.append(f"- {finding.field}: {finding.description}")
            if finding.retry_guidance:
                lines.append(f"  {finding.retry_guidance}")

    lines.extend(
        [
            "",
            "Verifier rules:",
            "1. Any non-null verified field must have web-backed field_sources.",
            "2. Key numeric fields and stakeholders should have at least 2 corroborating URLs when available online.",
            "3. For missing hub height, rotor diameter, or MEC, perform targeted searches and fetch authoritative pages before returning JSON.",
            "4. Prefer an official/developer/OEM/regulator source plus an independent corroborating source.",
            "",
            "Previous draft JSON:",
            report.to_json(indent=2),
        ]
    )
    return "\n".join(lines)


def _apply_quality_audit(report: WindFarmResearchReport, audit: QualityAuditResult) -> WindFarmResearchReport:
    """Attach audit findings to the report and downgrade confidence when evidence is weak."""
    existing = {(issue.code, issue.field, issue.description) for issue in report.issues}
    for finding in audit.findings:
        key = (finding.code, finding.field, finding.description)
        if key in existing:
            continue
        report.issues.append(
            DeepResearchIssue(
                code=finding.code,
                field=finding.field,
                description=finding.description,
            )
        )
        existing.add(key)

    if audit.blocking_findings:
        report.confidence = "low"
    elif audit.warning_findings and report.confidence == "high":
        report.confidence = "medium"

    if audit.findings:
        note = (
            f" Post-generation audit found {len(audit.blocking_findings)} blocking and "
            f"{len(audit.warning_findings)} warning evidence issue(s)."
        )
        if note.strip() not in report.verification_summary:
            report.verification_summary = f"{report.verification_summary.rstrip()}{note}"

    return report


def _format_key_field_metrics(report: WindFarmResearchReport) -> str:
    """Render the key experimental fields into a compact audit metric string."""
    parts: list[str] = []
    for field_name in _KEY_FIELD_COVERAGE_FIELDS:
        value = getattr(report.verified_fields, field_name)
        parts.append(
            f"{field_name}={'set' if value is not None else 'null'} "
            f"({len(_collect_web_sources_for_field(report, field_name))} web sources)"
        )
    return ", ".join(parts)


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

    trace_dir = _resolve_trace_dir()
    trace_dir.mkdir(parents=True, exist_ok=True)

    try:
        with _override_trace_dir(trace_dir):
            path = trace.save()
    except Exception as exc:
        logger.warning(
            "trace.save() failed for wind farm %s: %s. Falling back to UTF-8 trace export.",
            wind_farm_id,
            exc,
        )
        try:
            path = _save_trace_utf8(trace, trace_dir=trace_dir)
        except Exception as fallback_exc:
            logger.warning("Failed to save trace for wind farm %s: %s", wind_farm_id, fallback_exc)
            return None

    stored_path = _normalize_trace_path(path, trace_dir)
    logger.info("Saved TrajectoryKit trace for wind farm %s at %s", wind_farm_id, stored_path)
    return stored_path


def _save_trace_utf8(trace, *, trace_dir: Path | None = None) -> str:
    """Save trace JSON/HTML with UTF-8 encoding for Windows-safe trace capture."""
    import trajectorykit.tracing as tk_tracing  # type: ignore[import-untyped]

    trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else trace
    traces_dir = trace_dir or _resolve_trace_dir()
    traces_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_id = getattr(trace, "trace_id", "trace")
    json_path = traces_dir / f"trace_{timestamp}_{trace_id}.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(trace_dict, f, indent=2, default=str, ensure_ascii=False)

    if hasattr(tk_tracing, "render_trace_html"):
        html_path = json_path.with_suffix(".html")
        html = tk_tracing.render_trace_html(trace_dict)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)

    return str(json_path)


def _build_evidence(result: dict, trace_path: str | None) -> ResearchEvidence:
    """Extract persisted evidence metadata from a TrajectoryKit result dict."""
    trace = result.get("trace")
    if trace is None:
        return ResearchEvidence(trace_path=trace_path)

    if hasattr(trace, "compute_recursive_stats"):
        trace.compute_recursive_stats()

    tool_call_count = getattr(trace, "total_tool_calls_recursive", None)
    if not isinstance(tool_call_count, int):
        tool_call_count = getattr(trace, "total_tool_calls", None)
    if not isinstance(tool_call_count, int):
        tool_call_count = result.get("tool_calls", 0)
    if not isinstance(tool_call_count, int) or tool_call_count < 0:
        tool_call_count = 0

    created_at = getattr(trace, "started_at", None)
    if not isinstance(created_at, str) or not created_at.strip():
        created_at = None

    return ResearchEvidence(
        trace_path=trace_path,
        trace_created_at=created_at,
        tool_call_count=tool_call_count,
        fetched_urls=_collect_fetched_urls(trace),
    )


def _empty_verified_field_value(field_name: str) -> object:
    """Return the empty/default value for a verified field."""
    return [] if field_name == "stakeholders" else None


def _recompute_report_source_urls(report: WindFarmResearchReport) -> None:
    """Rebuild source_urls from field sources, recent developments, and existing URLs."""
    urls: list[str] = list(report.source_urls)
    for entry in report.field_sources.values():
        urls.extend(source for source in entry.sources if isinstance(source, str) and _is_web_url(source))
    for item in report.recent_developments:
        if isinstance(item.source_url, str) and _is_web_url(item.source_url):
            urls.append(item.source_url)
    report.source_urls = _dedupe_web_urls(urls)


def _limit_report_to_category(report: WindFarmResearchReport, category_name: str) -> WindFarmResearchReport:
    """Strip a normalized report down to the fields owned by a single category pass."""
    category = CATEGORY_DEFINITIONS[category_name]
    allowed_fields = set(category.field_names)

    for field_name in vars(report.verified_fields):
        if field_name in allowed_fields:
            continue
        setattr(report.verified_fields, field_name, _empty_verified_field_value(field_name))
        report.field_sources.pop(field_name, None)

    allowed_issue_fields = set(category.field_names)
    if category.include_classification:
        allowed_issue_fields.add("classification")
    if category.include_recent_developments:
        allowed_issue_fields.add("recent_developments")
    report.issues = [issue for issue in report.issues if issue.field in allowed_issue_fields]

    if not category.include_classification:
        report.classification = "other"
    if not category.include_recent_developments:
        report.recent_developments = []

    _recompute_report_source_urls(report)
    return report


def _serialize_report_context(report: WindFarmResearchReport, category_name: str) -> dict[str, Any]:
    """Convert a prior category report into compact JSON context for the next pass."""
    context: dict[str, Any] = {
        "verification_summary": report.verification_summary,
        "verified_fields": {},
    }
    for field_name in CATEGORY_DEFINITIONS[category_name].field_names:
        value = getattr(report.verified_fields, field_name)
        if field_name == "stakeholders":
            if value:
                context["verified_fields"][field_name] = value
            continue
        if value is not None:
            context["verified_fields"][field_name] = value

    if CATEGORY_DEFINITIONS[category_name].include_classification and report.classification != "other":
        context["classification"] = report.classification
    if report.recent_developments:
        context["recent_developments"] = [
            {
                "title": item.title,
                "date": item.date,
                "summary": item.summary,
                "source_url": item.source_url,
            }
            for item in report.recent_developments[:3]
        ]
    if report.source_urls:
        context["source_urls"] = report.source_urls[:8]
    if report.issues:
        context["issues"] = [
            {
                "code": issue.code,
                "field": issue.field,
                "description": issue.description,
            }
            for issue in report.issues[:5]
        ]
    return context


def _build_known_context(pass_artifacts: dict[str, PassArtifact]) -> dict[str, Any]:
    """Build compact cross-pass context for the next category prompt."""
    known_context: dict[str, Any] = {}
    for category_name in CATEGORY_ORDER:
        artifact = pass_artifacts.get(category_name)
        if artifact is None:
            continue
        known_context[category_name] = _serialize_report_context(artifact.report, category_name)
    return known_context


def _resolve_pipeline_config(config: dict) -> dict[str, Any]:
    """Return the category-pipeline config block when present."""
    pipeline_cfg = config.get("pipeline")
    if isinstance(pipeline_cfg, dict):
        return pipeline_cfg
    return {}


def _resolve_pipeline_categories(config: dict) -> list[str]:
    """Resolve the category pass order from config, falling back to defaults."""
    pipeline_cfg = _resolve_pipeline_config(config)
    configured = pipeline_cfg.get("categories")
    if not isinstance(configured, list):
        return list(CATEGORY_ORDER)

    categories: list[str] = []
    for item in configured:
        if not isinstance(item, str):
            continue
        name = item.strip()
        if name in CATEGORY_DEFINITIONS and name not in categories:
            categories.append(name)
    return categories or list(CATEGORY_ORDER)


def _resolve_category_min_web_fetches(config: dict, category_name: str) -> int:
    """Resolve the minimum fetched pages required for a category pass."""
    pipeline_cfg = _resolve_pipeline_config(config)
    configured = pipeline_cfg.get("min_web_fetches")
    if isinstance(configured, dict):
        value = _coerce_positive_int(configured.get(category_name))
        if value is not None:
            return value
    return _resolve_min_web_fetches(config)


def _resolve_synthesis_dispatch_settings(
    config: dict,
    model_name: str,
    *,
    temperature: float,
    max_tokens: int,
) -> dict[str, int | float | str | None]:
    """Resolve the compact synthesis-pass dispatch settings."""
    pipeline_cfg = _resolve_pipeline_config(config)
    turn_length = _coerce_positive_int(pipeline_cfg.get("synthesis_turn_length")) or min(_resolve_turn_length(config), 12)
    synthesis_temperature = _coerce_float(pipeline_cfg.get("synthesis_temperature"))
    if synthesis_temperature is None:
        synthesis_temperature = min(temperature, 0.2)
    synthesis_max_tokens = _coerce_positive_int(pipeline_cfg.get("synthesis_max_tokens")) or max_tokens
    synthesis_max_attempts = _coerce_positive_int(pipeline_cfg.get("synthesis_max_attempts")) or 1
    return {
        "turn_length": turn_length,
        "temperature": synthesis_temperature,
        "max_tokens": synthesis_max_tokens,
        "max_attempts": synthesis_max_attempts,
        "reasoning_effort": _resolve_reasoning_effort(config, model_name),
    }


def _make_category_error_report(
    category_name: str,
    wf_id: str,
    model_name: str,
    message: str,
    *,
    evidence: object | None = None,
) -> WindFarmResearchReport:
    """Build a category-scoped low-confidence report when a pass fails entirely."""
    category = CATEGORY_DEFINITIONS[category_name]
    issue_field = "classification" if category.include_classification else category.field_names[0]
    report = normalize_report(
        {
            "classification": "other",
            "confidence": "low",
            "verification_summary": message,
            "issues": [
                {
                    "code": "source_not_accessible",
                    "field": issue_field,
                    "description": message,
                }
            ],
            "source_urls": [],
        },
        wf_id,
        model_name=model_name,
        evidence=evidence,
    )
    return _limit_report_to_category(report, category_name)


def _audit_category_report(
    category_name: str,
    report: WindFarmResearchReport,
    trace,
    seed,
    *,
    min_fetched_pages: int = 2,
) -> QualityAuditResult:
    """Audit one category pass for fetch discipline and per-field source sufficiency."""
    category = CATEGORY_DEFINITIONS[category_name]
    audit = QualityAuditResult()
    fetched_urls = _collect_fetched_urls(trace) if trace is not None else []

    if trace is None or not _has_required_web_verification(trace, min_fetched_pages=min_fetched_pages):
        audit.findings.append(
            QualityAuditFinding(
                code="source_not_accessible",
                field="classification" if category.include_classification else category.field_names[0],
                description=(
                    f"{category.title} completed only {len(fetched_urls)} successful fetch_webpage call(s); "
                    f"at least {min_fetched_pages} fetched pages are required for this pass."
                ),
                retry_guidance=(
                    "Search again for authoritative pages in this category and fetch at least one official plus one corroborating page."
                ),
            )
        )

    for field_name in category.field_names:
        value = getattr(report.verified_fields, field_name)
        has_value = bool(value) if field_name == "stakeholders" else value is not None
        web_sources = _collect_web_sources_for_field(report, field_name)
        required_sources = 2 if field_name in _MULTI_SOURCE_REQUIRED_FIELDS else 1

        if has_value and len(web_sources) < required_sources:
            audit.findings.append(
                QualityAuditFinding(
                    code="low_confidence",
                    field=field_name,
                    description=(
                        f"{_humanize_field_name(field_name).capitalize()} has only {len(web_sources)} supporting web source URL. "
                        f"This pass expects at least {required_sources} corroborating URL(s) when possible."
                    ),
                    retry_guidance=_make_field_retry_guidance(field_name, report, seed),
                )
            )

        if not has_value and field_name in _TARGETED_SEARCH_FIELDS and trace is not None and not _has_targeted_search(trace, field_name, report, seed):
            audit.findings.append(
                QualityAuditFinding(
                    code="missing_value",
                    field=field_name,
                    description=(
                        f"{_humanize_field_name(field_name).capitalize()} is still missing and no targeted search for that field "
                        "was observed in this pass."
                    ),
                    retry_guidance=_make_field_retry_guidance(field_name, report, seed),
                )
            )

    if category.include_recent_developments and report.recent_developments and not any(
        _is_recent_development_date(item.date) for item in report.recent_developments
    ):
        audit.findings.append(
            QualityAuditFinding(
                code="low_confidence",
                field="recent_developments",
                description="Recent developments were returned for this pass, but none are dated within the last 24 months.",
                blocking=False,
                retry_guidance="Refresh recent developments using sources from the last 24 months.",
            )
        )

    return audit


def _make_category_retry_prompt(
    category_name: str,
    audit: QualityAuditResult,
    trace,
    report: WindFarmResearchReport | None,
    seed,
    *,
    min_fetched_pages: int = 2,
) -> str:
    """Build targeted retry guidance for a category pass."""
    category = CATEGORY_DEFINITIONS[category_name]
    fetched_urls = _collect_fetched_urls(trace) if trace is not None else []
    search_queries = _collect_search_queries(trace) if trace is not None else []
    lines = [
        f"IMPORTANT: Retry only the {category.title} category.",
        "",
        f"In-scope fields: {', '.join(category.field_names)}.",
        "Do not try to complete the whole report in this pass.",
    ]

    if len(fetched_urls) < min_fetched_pages:
        lines.extend(
            [
                "",
                (
                    f"You completed {len(fetched_urls)} successful fetch_webpage call(s), but this pass requires at least "
                    f"{min_fetched_pages}."
                ),
                "Fetch an official / OEM / regulator page plus a corroborating source before returning JSON.",
            ]
        )
    if search_queries:
        lines.append(f"Recent search queries: {'; '.join(search_queries[-3:])}")

    if audit.blocking_findings:
        lines.extend(["", "Fix these blocking issues before returning JSON:"])
        for finding in audit.blocking_findings:
            lines.append(f"- {finding.field}: {finding.description}")
            if finding.retry_guidance:
                lines.append(f"  {finding.retry_guidance}")

    if audit.warning_findings:
        lines.extend(["", "Also improve these non-blocking issues if possible:"])
        for finding in audit.warning_findings:
            lines.append(f"- {finding.field}: {finding.description}")

    if report is not None and report.source_urls:
        lines.append("")
        lines.append(f"Already cited URLs in this pass: {', '.join(report.source_urls[:6])}")
    if seed is not None:
        lines.append("Use the seed only as context. Do not copy values without web confirmation.")

    return "\n".join(lines)


def _dedupe_issue_dicts(issues: list[dict[str, str]]) -> list[dict[str, str]]:
    """Deduplicate issue dicts while preserving order."""
    seen: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, str]] = []
    for issue in issues:
        key = (issue["code"], issue["field"], issue["description"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(issue)
    return deduped


def _dedupe_recent_development_dicts(items: list[dict[str, str | None]]) -> list[dict[str, str | None]]:
    """Deduplicate recent-development dicts while preserving order."""
    seen: set[tuple[str, str | None, str]] = set()
    deduped: list[dict[str, str | None]] = []
    for item in items:
        key = (str(item.get("title", "")), item.get("date"), str(item.get("source_url", "")))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _merge_category_reports(
    pass_artifacts: dict[str, PassArtifact],
    *,
    seed,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Merge category pass reports deterministically into one candidate report payload."""
    merged_verified_fields: dict[str, Any] = {field_name: _empty_verified_field_value(field_name) for field_name in CATEGORY_DEFINITIONS["overview"].field_names}
    for field_name in _MULTI_SOURCE_REQUIRED_FIELDS | {"turbine_model", "turbine_oem", "mec_mw", "hub_height_m"}:
        merged_verified_fields.setdefault(field_name, _empty_verified_field_value(field_name))
    for field_name in ("turbine_model", "turbine_oem", "turbine_rated_power_mw", "turbine_rotor_diameter_m", "hub_height_m", "mec_mw"):
        merged_verified_fields.setdefault(field_name, _empty_verified_field_value(field_name))

    merged_field_sources: dict[str, list[str]] = {}
    merged_issues: list[dict[str, str]] = []
    merged_recent_developments: list[dict[str, str | None]] = []
    merged_source_urls: list[str] = []
    pass_summaries: dict[str, str] = {}
    classification = "other"

    for category_name in CATEGORY_ORDER:
        artifact = pass_artifacts.get(category_name)
        if artifact is None:
            continue
        report = artifact.report
        pass_summaries[category_name] = report.verification_summary
        category = CATEGORY_DEFINITIONS[category_name]

        if category.include_classification:
            classification = report.classification
        if category.include_recent_developments:
            merged_recent_developments.extend(
                {
                    "title": item.title,
                    "date": item.date,
                    "summary": item.summary,
                    "source_url": item.source_url,
                }
                for item in report.recent_developments
            )

        for issue in report.issues:
            merged_issues.append(
                {
                    "code": issue.code,
                    "field": issue.field,
                    "description": issue.description,
                }
            )

        merged_source_urls.extend(report.source_urls)

        for field_name in category.field_names:
            value = getattr(report.verified_fields, field_name)
            if field_name == "stakeholders":
                if value:
                    merged_verified_fields[field_name] = list(value)
            elif value is not None:
                merged_verified_fields[field_name] = value

            entry = report.field_sources.get(field_name)
            if entry is not None and entry.sources:
                merged_field_sources[field_name] = list(entry.sources)

    merged_verified_fields.setdefault("status", None)
    merged_verified_fields.setdefault("stakeholders", [])
    merged_verified_fields.setdefault("capacity_mw", None)
    merged_verified_fields.setdefault("mec_mw", None)
    merged_verified_fields.setdefault("n_turbines", None)
    merged_verified_fields.setdefault("turbine_model", None)
    merged_verified_fields.setdefault("turbine_oem", None)
    merged_verified_fields.setdefault("turbine_rated_power_mw", None)
    merged_verified_fields.setdefault("turbine_rotor_diameter_m", None)
    merged_verified_fields.setdefault("hub_height_m", None)
    merged_verified_fields.setdefault("foundation_type", None)
    merged_verified_fields.setdefault("fully_commissioned_date", None)

    summary_lines = [summary for summary in pass_summaries.values() if isinstance(summary, str) and summary.strip()]
    verification_summary = " ".join(summary_lines[:4]) if summary_lines else f"Category pipeline gathered evidence for {getattr(seed, 'name', 'the wind farm')}."

    return (
        {
            "classification": classification,
            "confidence": "medium",
            "verification_summary": verification_summary,
            "verified_fields": merged_verified_fields,
            "field_sources": {field_name: urls for field_name, urls in merged_field_sources.items() if urls},
            "issues": _dedupe_issue_dicts(merged_issues),
            "recent_developments": _dedupe_recent_development_dicts(merged_recent_developments)[:3],
            "source_urls": _dedupe_web_urls(merged_source_urls),
        },
        pass_summaries,
    )


def _trace_tool_call_count(trace) -> int:
    """Return a total tool-call count for a trace-like object."""
    return sum(_collect_tool_counts(trace).values())


def _combine_traces(pass_artifacts: list[PassArtifact]):
    """Combine multiple pass traces into one trace-like object for auditing/evidence aggregation."""
    traces = [artifact.trace for artifact in pass_artifacts if artifact.trace is not None]
    if not traces:
        return None

    turns: list[Any] = []
    started_at: str | None = None
    total_tool_calls = 0
    for trace in traces:
        trace_turns = getattr(trace, "turns", None)
        if isinstance(trace_turns, list):
            turns.extend(trace_turns)
        if started_at is None:
            candidate = getattr(trace, "started_at", None)
            if isinstance(candidate, str) and candidate.strip():
                started_at = candidate
        total_tool_calls += _trace_tool_call_count(trace)

    return SimpleNamespace(
        turns=turns,
        started_at=started_at,
        total_tool_calls=total_tool_calls,
        total_tool_calls_recursive=total_tool_calls,
        compute_recursive_stats=lambda: None,
    )


def _save_trace_bundle(wind_farm_id: str, pass_artifacts: list[PassArtifact], aggregated_evidence: ResearchEvidence) -> str | None:
    """Persist a trace-bundle manifest that points to all pass-level traces."""
    if not any(artifact.trace_path for artifact in pass_artifacts):
        return None

    trace_dir = _resolve_trace_dir()
    trace_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle_path = trace_dir / f"trace_bundle_{timestamp}_{wind_farm_id}.json"
    payload = {
        "wind_farm_id": wind_farm_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "passes": [
            {
                "name": artifact.name,
                "trace_path": artifact.trace_path,
                "tool_call_count": artifact.evidence.tool_call_count,
                "fetched_urls": artifact.evidence.fetched_urls,
            }
            for artifact in pass_artifacts
        ],
        "aggregated_evidence": {
            "tool_call_count": aggregated_evidence.tool_call_count,
            "fetched_urls": aggregated_evidence.fetched_urls,
            "trace_created_at": aggregated_evidence.trace_created_at,
        },
    }
    with open(bundle_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return _normalize_trace_path(bundle_path, trace_dir)


def _compose_final_raw_report(
    merged_candidate: dict[str, Any],
    synthesis_report: WindFarmResearchReport | None,
) -> dict[str, Any]:
    """Combine deterministic merged category output with synthesis top-level fields."""
    final_raw = dict(merged_candidate)
    final_raw["issues"] = list(merged_candidate.get("issues", []))
    final_raw["recent_developments"] = list(merged_candidate.get("recent_developments", []))
    final_raw["source_urls"] = list(merged_candidate.get("source_urls", []))

    if synthesis_report is None:
        final_raw["confidence"] = "low" if final_raw["issues"] else "medium"
        final_raw["verification_summary"] = final_raw.get(
            "verification_summary",
            "Category pipeline produced a deterministic merged report but the final synthesis pass did not return valid JSON.",
        )
        return final_raw

    final_raw["classification"] = synthesis_report.classification
    final_raw["confidence"] = synthesis_report.confidence
    final_raw["verification_summary"] = synthesis_report.verification_summary
    final_raw["issues"] = _dedupe_issue_dicts(
        [
            *final_raw["issues"],
            *[
                {
                    "code": issue.code,
                    "field": issue.field,
                    "description": issue.description,
                }
                for issue in synthesis_report.issues
            ],
        ]
    )
    if synthesis_report.recent_developments:
        final_raw["recent_developments"] = _dedupe_recent_development_dicts(
            [
                {
                    "title": item.title,
                    "date": item.date,
                    "summary": item.summary,
                    "source_url": item.source_url,
                }
                for item in synthesis_report.recent_developments
            ]
        )[:3]
    final_raw["source_urls"] = _dedupe_web_urls([*final_raw["source_urls"], *synthesis_report.source_urls])
    return final_raw


def _run_category_pass(
    *,
    category_name: str,
    seed,
    wf_id: str,
    config: dict,
    model_name: str,
    attempt_plan: list[dict[str, int | float | str | None]],
    min_fetched_pages: int,
    known_context: dict[str, Any],
    dispatch,
    tk_agent,
    tk_tools,
    api_url: str,
    api_key: str,
    verbose: bool,
) -> PassArtifact:
    """Execute one category pass with retries and pass-level audit guidance."""
    active_prompt = build_category_prompt(seed, category_name, known_context=known_context)
    best_report: WindFarmResearchReport | None = None
    best_audit: QualityAuditResult | None = None
    best_trace = None
    best_trace_path: str | None = None
    best_evidence = ResearchEvidence()

    for attempt, attempt_cfg in enumerate(attempt_plan, start=1):
        with _override_agent_runtime(
            tk_agent,
            model_name=model_name,
            api_url=api_url,
            api_key=api_key,
        ), _patch_custom_tools(tk_tools, tk_agent=tk_agent, config=config):
            logger.info(
                "Dispatching %s category for %s (attempt=%d, turn_length=%d, temperature=%.2f, max_tokens=%d)…",
                category_name,
                wf_id,
                attempt,
                int(attempt_cfg["turn_length"]),
                float(attempt_cfg["temperature"]),
                int(attempt_cfg["max_tokens"]),
            )
            result = dispatch(
                **_build_dispatch_kwargs(
                    dispatch,
                    user_input=active_prompt,
                    turn_length=int(attempt_cfg["turn_length"]),
                    verbose=verbose,
                    max_tokens=int(attempt_cfg["max_tokens"]),
                    temperature=float(attempt_cfg["temperature"]),
                    reasoning_effort=attempt_cfg.get("reasoning_effort") if isinstance(attempt_cfg.get("reasoning_effort"), str) else None,
                )
            )

        trace = result.get("trace")
        trace_path = _maybe_save_trace(result, f"{wf_id}_{category_name}")
        evidence = _build_evidence(result, trace_path)
        raw_response = result.get("final_response", "").strip()

        if not raw_response:
            if attempt < len(attempt_plan):
                active_prompt = build_category_prompt(
                    seed,
                    category_name,
                    known_context=known_context,
                    extra_instructions=(
                        f"Your previous {CATEGORY_DEFINITIONS[category_name].title} attempt returned no final JSON. "
                        "Return valid JSON for only this category and complete the required search/fetch plan."
                    ),
                )
                continue
            break

        try:
            parsed = _extract_json(raw_response)
        except json.JSONDecodeError:
            if attempt < len(attempt_plan):
                active_prompt = build_category_prompt(
                    seed,
                    category_name,
                    known_context=known_context,
                    extra_instructions=(
                        "Your previous response was not valid JSON. Return only the JSON object for this category and do not include prose."
                    ),
                )
                continue
            break

        candidate_report = _limit_report_to_category(
            normalize_report(parsed, wf_id, model_name=model_name, evidence=evidence),
            category_name,
        )
        audit = _audit_category_report(
            category_name,
            candidate_report,
            trace,
            seed,
            min_fetched_pages=min_fetched_pages,
        )

        if best_audit is None or _audit_score(audit) < _audit_score(best_audit):
            best_report = candidate_report
            best_audit = audit
            best_trace = trace
            best_trace_path = trace_path
            best_evidence = evidence

        logger.info(
            "Category audit for %s after attempt %d: %d blocking, %d warning.",
            category_name,
            attempt,
            len(audit.blocking_findings),
            len(audit.warning_findings),
        )

        if audit.needs_retry() and attempt < len(attempt_plan):
            active_prompt = build_category_prompt(
                seed,
                category_name,
                known_context=known_context,
                extra_instructions=_make_category_retry_prompt(
                    category_name,
                    audit,
                    trace,
                    candidate_report,
                    seed,
                    min_fetched_pages=min_fetched_pages,
                ),
            )
            continue

        return PassArtifact(
            name=category_name,
            report=_apply_quality_audit(candidate_report, audit),
            trace=trace,
            trace_path=trace_path,
            evidence=evidence,
        )

    if best_report is not None and best_audit is not None:
        return PassArtifact(
            name=category_name,
            report=_apply_quality_audit(best_report, best_audit),
            trace=best_trace,
            trace_path=best_trace_path,
            evidence=best_evidence,
        )

    return PassArtifact(
        name=category_name,
        report=_make_category_error_report(
            category_name,
            wf_id,
            model_name,
            f"The {CATEGORY_DEFINITIONS[category_name].title} pass did not return valid JSON.",
        ),
        trace=None,
        trace_path=None,
        evidence=ResearchEvidence(),
    )


def _run_synthesis_pass(
    *,
    seed,
    wf_id: str,
    model_name: str,
    config: dict,
    temperature: float,
    max_tokens: int,
    merged_candidate: dict[str, Any],
    pass_summaries: dict[str, str],
    dispatch,
    tk_agent,
    tk_tools,
    api_url: str,
    api_key: str,
    verbose: bool,
) -> PassArtifact | None:
    """Execute the compact final synthesis pass, falling back to deterministic merge on failure."""
    settings = _resolve_synthesis_dispatch_settings(config, model_name, temperature=temperature, max_tokens=max_tokens)
    active_prompt = build_synthesis_prompt(seed, merged_candidate=merged_candidate, pass_summaries=pass_summaries)
    max_attempts = int(settings["max_attempts"])

    for attempt in range(1, max_attempts + 1):
        with _override_agent_runtime(
            tk_agent,
            model_name=model_name,
            api_url=api_url,
            api_key=api_key,
        ), _patch_custom_tools(tk_tools, tk_agent=tk_agent, config=config):
            logger.info(
                "Dispatching synthesis pass for %s (attempt=%d, turn_length=%d, temperature=%.2f, max_tokens=%d)…",
                wf_id,
                attempt,
                int(settings["turn_length"]),
                float(settings["temperature"]),
                int(settings["max_tokens"]),
            )
            result = dispatch(
                **_build_dispatch_kwargs(
                    dispatch,
                    user_input=active_prompt,
                    turn_length=int(settings["turn_length"]),
                    verbose=verbose,
                    max_tokens=int(settings["max_tokens"]),
                    temperature=float(settings["temperature"]),
                    reasoning_effort=settings.get("reasoning_effort") if isinstance(settings.get("reasoning_effort"), str) else None,
                )
            )

        trace = result.get("trace")
        trace_path = _maybe_save_trace(result, f"{wf_id}_synthesis")
        evidence = _build_evidence(result, trace_path)
        raw_response = result.get("final_response", "").strip()
        if not raw_response:
            if attempt < max_attempts:
                active_prompt = build_synthesis_prompt(
                    seed,
                    merged_candidate=merged_candidate,
                    pass_summaries=pass_summaries,
                    extra_instructions="Your previous response returned no final JSON. Return only the final report JSON.",
                )
                continue
            return None

        try:
            parsed = _extract_json(raw_response)
        except json.JSONDecodeError:
            if attempt < max_attempts:
                active_prompt = build_synthesis_prompt(
                    seed,
                    merged_candidate=merged_candidate,
                    pass_summaries=pass_summaries,
                    extra_instructions="Your previous synthesis response was not valid JSON. Return only the final JSON object.",
                )
                continue
            return None

        return PassArtifact(
            name="synthesis",
            report=normalize_report(parsed, wf_id, model_name=model_name, evidence=evidence),
            trace=trace,
            trace_path=trace_path,
            evidence=evidence,
        )

    return None


def _resolve_parallel_cloud_passes_enabled(config: dict, api_url: str) -> bool:
    """Return True when cloud category fan-out is enabled for this run."""
    if _is_local_api_url(api_url):
        return False

    pipeline_cfg = _resolve_pipeline_config(config)
    enabled = pipeline_cfg.get("parallel_cloud_passes")
    if isinstance(enabled, bool):
        return enabled
    return True


def _resolve_parallel_category_names(config: dict, api_url: str, categories: list[str]) -> list[str]:
    """Resolve which category names may run in parallel for cloud providers."""
    if not _resolve_parallel_cloud_passes_enabled(config, api_url):
        return []

    pipeline_cfg = _resolve_pipeline_config(config)
    configured = pipeline_cfg.get("parallel_categories")
    if not isinstance(configured, list):
        configured = ["turbine_specs", "hub_height", "grid_export"]

    resolved: list[str] = []
    for item in configured:
        if not isinstance(item, str):
            continue
        name = item.strip()
        if name in categories and name not in resolved:
            resolved.append(name)
    return resolved


def _resolve_parallel_max_workers(config: dict, category_count: int) -> int:
    """Resolve the worker cap for cloud category fan-out."""
    pipeline_cfg = _resolve_pipeline_config(config)
    configured = _coerce_positive_int(pipeline_cfg.get("parallel_max_workers")) or 3
    return max(1, min(configured, category_count))


def _import_trajectorykit_runtime():
    """Import TrajectoryKit runtime modules lazily so workers can do the same."""
    import trajectorykit.agent as tk_agent  # type: ignore[import-untyped]
    import trajectorykit.tool_store as tk_tools  # type: ignore[import-untyped]
    from trajectorykit import dispatch  # type: ignore[import-untyped]

    return dispatch, tk_agent, tk_tools


def _trace_payload_from_trace(trace):
    """Serialize a trace-like object to a plain payload for process handoff."""
    if trace is None:
        return None
    if hasattr(trace, "to_dict"):
        return trace.to_dict()
    if isinstance(trace, dict):
        return trace
    return json.loads(json.dumps(trace, default=str))


def _trace_like_from_payload(payload):
    """Rebuild a trace-like object from a serialized payload."""
    if isinstance(payload, dict):
        return SimpleNamespace(**{key: _trace_like_from_payload(value) for key, value in payload.items()})
    if isinstance(payload, list):
        return [_trace_like_from_payload(item) for item in payload]
    return payload


def _serialize_pass_artifact(artifact: PassArtifact) -> dict[str, Any]:
    """Serialize a pass artifact so it can cross process boundaries safely."""
    return {
        "name": artifact.name,
        "report": artifact.report,
        "trace_payload": _trace_payload_from_trace(artifact.trace),
        "trace_path": artifact.trace_path,
        "evidence": artifact.evidence,
    }


def _deserialize_pass_artifact(payload: dict[str, Any]) -> PassArtifact:
    """Rehydrate a pass artifact that was produced in another process."""
    trace_payload = payload.get("trace_payload")
    trace = _trace_like_from_payload(trace_payload) if trace_payload is not None else None

    evidence = payload.get("evidence")
    if isinstance(evidence, dict):
        evidence = ResearchEvidence(**evidence)
    if not isinstance(evidence, ResearchEvidence):
        evidence = ResearchEvidence()

    report = payload.get("report")
    if not isinstance(report, WindFarmResearchReport):
        raise TypeError("Parallel category worker returned an invalid report payload.")

    trace_path = payload.get("trace_path")
    if not isinstance(trace_path, str) or not trace_path.strip():
        trace_path = None

    return PassArtifact(
        name=str(payload.get("name", "")),
        report=report,
        trace=trace,
        trace_path=trace_path,
        evidence=evidence,
    )


def _run_category_pass_worker(
    *,
    category_name: str,
    seed,
    wf_id: str,
    config: dict,
    model_name: str,
    attempt_plan: list[dict[str, int | float | str | None]],
    min_fetched_pages: int,
    known_context: dict[str, Any],
    api_url: str,
    api_key: str,
    verbose: bool,
) -> dict[str, Any]:
    """Run one category pass in an isolated worker process."""
    dispatch, tk_agent, tk_tools = _import_trajectorykit_runtime()
    artifact = _run_category_pass(
        category_name=category_name,
        seed=seed,
        wf_id=wf_id,
        config=config,
        model_name=model_name,
        attempt_plan=attempt_plan,
        min_fetched_pages=min_fetched_pages,
        known_context=known_context,
        dispatch=dispatch,
        tk_agent=tk_agent,
        tk_tools=tk_tools,
        api_url=api_url,
        api_key=api_key,
        verbose=verbose,
    )
    return _serialize_pass_artifact(artifact)


def _run_parallel_category_group(
    *,
    category_names: list[str],
    seed,
    wf_id: str,
    config: dict,
    model_name: str,
    attempt_plan: list[dict[str, int | float | str | None]],
    known_context: dict[str, Any],
    dispatch,
    tk_agent,
    tk_tools,
    api_url: str,
    api_key: str,
    verbose: bool,
) -> dict[str, PassArtifact]:
    """Run a contiguous cloud-only category group in isolated worker processes."""
    if len(category_names) <= 1:
        category_name = category_names[0]
        return {
            category_name: _run_category_pass(
                category_name=category_name,
                seed=seed,
                wf_id=wf_id,
                config=config,
                model_name=model_name,
                attempt_plan=attempt_plan,
                min_fetched_pages=_resolve_category_min_web_fetches(config, category_name),
                known_context=known_context,
                dispatch=dispatch,
                tk_agent=tk_agent,
                tk_tools=tk_tools,
                api_url=api_url,
                api_key=api_key,
                verbose=verbose,
            )
        }

    logger.info(
        "Running cloud category group in parallel for %s: %s",
        wf_id,
        ", ".join(category_names),
    )
    results: dict[str, PassArtifact] = {}
    failed_categories: list[str] = []
    max_workers = _resolve_parallel_max_workers(config, len(category_names))

    try:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp.get_context("spawn"),
        ) as executor:
            futures = {
                executor.submit(
                    _run_category_pass_worker,
                    category_name=category_name,
                    seed=seed,
                    wf_id=wf_id,
                    config=config,
                    model_name=model_name,
                    attempt_plan=attempt_plan,
                    min_fetched_pages=_resolve_category_min_web_fetches(config, category_name),
                    known_context=known_context,
                    api_url=api_url,
                    api_key=api_key,
                    verbose=verbose,
                ): category_name
                for category_name in category_names
            }

            for future in as_completed(futures):
                category_name = futures[future]
                try:
                    results[category_name] = _deserialize_pass_artifact(future.result())
                except Exception as exc:
                    logger.warning(
                        "Parallel category %s failed for %s; rerunning sequentially. Error: %s",
                        category_name,
                        wf_id,
                        exc,
                    )
                    failed_categories.append(category_name)
    except Exception as exc:
        logger.warning(
            "Cloud parallel category execution could not start for %s; falling back to sequential execution. Error: %s",
            wf_id,
            exc,
        )
        failed_categories = list(category_names)
        results = {}

    for category_name in failed_categories:
        results[category_name] = _run_category_pass(
            category_name=category_name,
            seed=seed,
            wf_id=wf_id,
            config=config,
            model_name=model_name,
            attempt_plan=attempt_plan,
            min_fetched_pages=_resolve_category_min_web_fetches(config, category_name),
            known_context=known_context,
            dispatch=dispatch,
            tk_agent=tk_agent,
            tk_tools=tk_tools,
            api_url=api_url,
            api_key=api_key,
            verbose=verbose,
        )

    return {category_name: results[category_name] for category_name in category_names}


def _execute_category_pipeline(
    *,
    categories: list[str],
    seed,
    wf_id: str,
    config: dict,
    model_name: str,
    attempt_plan: list[dict[str, int | float | str | None]],
    dispatch,
    tk_agent,
    tk_tools,
    api_url: str,
    api_key: str,
    verbose: bool,
) -> dict[str, PassArtifact]:
    """Run the category pipeline, using cloud-only process fan-out where configured."""
    pass_artifacts: dict[str, PassArtifact] = {}
    parallel_categories = set(_resolve_parallel_category_names(config, api_url, categories))

    index = 0
    while index < len(categories):
        category_name = categories[index]
        if category_name not in parallel_categories:
            known_context = _build_known_context(pass_artifacts)
            pass_artifacts[category_name] = _run_category_pass(
                category_name=category_name,
                seed=seed,
                wf_id=wf_id,
                config=config,
                model_name=model_name,
                attempt_plan=attempt_plan,
                min_fetched_pages=_resolve_category_min_web_fetches(config, category_name),
                known_context=known_context,
                dispatch=dispatch,
                tk_agent=tk_agent,
                tk_tools=tk_tools,
                api_url=api_url,
                api_key=api_key,
                verbose=verbose,
            )
            index += 1
            continue

        group: list[str] = []
        while index < len(categories) and categories[index] in parallel_categories:
            group.append(categories[index])
            index += 1

        if not group:
            continue

        known_context = _build_known_context(pass_artifacts)
        group_artifacts = _run_parallel_category_group(
            category_names=group,
            seed=seed,
            wf_id=wf_id,
            config=config,
            model_name=model_name,
            attempt_plan=attempt_plan,
            known_context=known_context,
            dispatch=dispatch,
            tk_agent=tk_agent,
            tk_tools=tk_tools,
            api_url=api_url,
            api_key=api_key,
            verbose=verbose,
        )
        for grouped_name in group:
            pass_artifacts[grouped_name] = group_artifacts[grouped_name]

    return pass_artifacts


def _build_dry_run_prompts(seed, categories: list[str]) -> dict[str, str]:
    """Build representative prompts for dry-run output."""
    prompts = {category_name: build_category_prompt(seed, category_name) for category_name in categories}
    prompts["synthesis"] = build_synthesis_prompt(
        seed,
        merged_candidate={
            "classification": "other",
            "confidence": "low",
            "verification_summary": "",
            "verified_fields": {},
            "field_sources": {},
            "issues": [],
            "recent_developments": [],
            "source_urls": [],
        },
        pass_summaries={},
    )
    return prompts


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
    model_name = _resolve_model_name(config)
    temperature = _resolve_temperature(config, model_name)
    max_tokens = _resolve_max_tokens(config)
    attempt_plan = _build_attempt_plan(config, model_name, temperature=temperature, max_tokens=max_tokens)
    min_web_fetches = _resolve_min_web_fetches(config)
    wf_id = str(wind_farm_id)
    evidence = ResearchEvidence()
    categories = _resolve_pipeline_categories(config)

    seed = get_research_seed(wind_farm_id)
    if seed is None:
        return make_error_report(wf_id, f"Wind farm {wf_id} not found in database.", model_name)

    if dry_run:
        prompts = _build_dry_run_prompts(seed, categories)
        logger.info("DRY RUN — built %d category/synthesis prompts for wind farm %s", len(prompts), seed.name)
        print(json.dumps(prompts, indent=2))
        return make_error_report(wf_id, "Dry run — no research performed.", model_name)

    try:
        dispatch, tk_agent, tk_tools = _import_trajectorykit_runtime()
        api_url = _resolve_api_url(config)
        if _is_ollama_api_url(api_url):
            _ensure_ollama_ready(model_name, api_url)
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        pass_artifacts = _execute_category_pipeline(
            categories=categories,
            seed=seed,
            wf_id=wf_id,
            config=config,
            model_name=model_name,
            attempt_plan=attempt_plan,
            dispatch=dispatch,
            tk_agent=tk_agent,
            tk_tools=tk_tools,
            api_url=api_url,
            api_key=api_key,
            verbose=verbose,
        )

        merged_candidate, pass_summaries = _merge_category_reports(pass_artifacts, seed=seed)
        synthesis_artifact = _run_synthesis_pass(
            seed=seed,
            wf_id=wf_id,
            model_name=model_name,
            config=config,
            temperature=temperature,
            max_tokens=max_tokens,
            merged_candidate=merged_candidate,
            pass_summaries=pass_summaries,
            dispatch=dispatch,
            tk_agent=tk_agent,
            tk_tools=tk_tools,
            api_url=api_url,
            api_key=api_key,
            verbose=verbose,
        )

        all_artifacts = list(pass_artifacts.values())
        if synthesis_artifact is not None:
            all_artifacts.append(synthesis_artifact)

        combined_trace = _combine_traces(all_artifacts)
        if combined_trace is not None:
            provisional_evidence = _build_evidence(
                {"trace": combined_trace, "tool_calls": _trace_tool_call_count(combined_trace)},
                None,
            )
            bundle_path = _save_trace_bundle(wf_id, all_artifacts, provisional_evidence)
            evidence = _build_evidence(
                {"trace": combined_trace, "tool_calls": _trace_tool_call_count(combined_trace)},
                bundle_path,
            )
        else:
            evidence = ResearchEvidence()

        final_raw = _compose_final_raw_report(
            merged_candidate,
            synthesis_artifact.report if synthesis_artifact is not None else None,
        )
        report = normalize_report(
            final_raw,
            wf_id,
            model_name,
            seed=seed,
            evidence=evidence,
        )

        if combined_trace is not None:
            final_audit = _audit_report(report, combined_trace, seed, min_fetched_pages=min_web_fetches)
            logger.info(
                "Final quality audit for wind farm %s: %d blocking, %d warning. %s",
                wf_id,
                len(final_audit.blocking_findings),
                len(final_audit.warning_findings),
                _format_key_field_metrics(report),
            )
            report = _apply_quality_audit(report, final_audit)
        else:
            report = _apply_quality_audit(
                report,
                QualityAuditResult(
                    findings=[
                        QualityAuditFinding(
                            code="source_not_accessible",
                            field="classification",
                            description="Category pipeline completed without any trace evidence to audit.",
                        )
                    ]
                ),
            )

    except ImportError:
        return make_error_report(
            wf_id,
            "TrajectoryKit is not installed. Run: pip install trajectorykit",
            model_name,
            evidence=evidence,
        )
    except json.JSONDecodeError as exc:
        return make_error_report(
            wf_id,
            f"Failed to parse TrajectoryKit JSON output: {exc}",
            model_name,
            evidence=evidence,
        )
    except Exception as exc:
        return make_error_report(
            wf_id,
            f"Research failed: {exc}",
            model_name,
            evidence=evidence,
        )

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
    on_progress: Callable[[int, int, WindFarmResearchReport], None] | None = None,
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

        if not dry_run and i < total - 1 and delay > 0:
            time.sleep(delay)

    return reports
