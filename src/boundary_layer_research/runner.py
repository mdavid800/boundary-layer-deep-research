"""TrajectoryKit dispatch wrapper — runs research for a single wind farm."""

from __future__ import annotations

from contextlib import contextmanager
import base64
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import inspect
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, unquote, urlparse

import yaml
from dotenv import load_dotenv

from boundary_layer_research.prompt import build_prompt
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


def _make_searxng_search(base_url: str) -> Callable[[str, int], str]:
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
            )
        except Exception as exc:
            return (
                f"Search backend: SearXNG ({normalized_base_url})\n"
                f"SearXNG search error: {exc}"
            )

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


def _search_bing_html(query: str, num_results: int) -> list[dict[str, str]]:
    """Execute a Bing HTML search and return parsed results."""
    import requests as _req

    resp = _req.get(
        "https://www.bing.com/search",
        params={"q": query},
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0 (compatible; BoundaryLayerResearch/1.0)"},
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


def _ddg_search(q: str, num_results: int = 10, note: str | None = None) -> str:
    """Search via DuckDuckGo's HTML endpoint without requiring an extra client library."""
    import requests as _req

    try:
        resp = _req.post(
            "https://html.duckduckgo.com/html/",
            data={"q": q},
            timeout=20,
            headers={"User-Agent": "Mozilla/5.0 (compatible; BoundaryLayerResearch/1.0)"},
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


def _resolve_search_fn():
    """Pick the best available search backend.

    Priority: SERP_API_KEY (SerpAPI) → SEARXNG_URL (local SearXNG) → DuckDuckGo.
    Returns (function, label) or (None, None) if nothing is available.
    """
    if os.environ.get("SERP_API_KEY"):
        return None, "serpapi"  # keep trajectorykit's built-in implementation

    configured_searxng = os.environ.get("SEARXNG_URL")
    if configured_searxng:
        if _searxng_is_available(configured_searxng):
            return _make_searxng_search(configured_searxng), f"SearXNG ({configured_searxng})"
        warning = (
            f"Configured SearXNG is unavailable at {configured_searxng}; "
            "using DuckDuckGo HTML fallback instead."
        )
        logger.warning(warning)
        return _make_duckduckgo_search(warning), "DuckDuckGo HTML"

    for port in (8888, 8080):
        base_url = f"http://localhost:{port}"
        if _searxng_is_available(base_url):
            return _make_searxng_search(base_url), f"SearXNG (auto-detected localhost:{port})"

    return _make_duckduckgo_search("No live SearXNG instance detected; using DuckDuckGo HTML fallback."), "DuckDuckGo HTML"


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
def _patch_custom_tools(tk_tools, tk_agent=None) -> Iterator[None]:
    """Register repo-specific tool behavior for a single TrajectoryKit dispatch."""
    search_fn, label = _resolve_search_fn()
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
    elif label == "serpapi":
        logger.info("Using SerpAPI for search (SERP_API_KEY set)")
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


def _collect_fetched_urls(trace) -> list[str]:
    seen: set[str] = set()
    fetched_urls: list[str] = []

    for tool_call in _iter_tool_calls(trace):
        if getattr(tool_call, "tool_name", None) != "fetch_webpage":
            continue
        output = getattr(tool_call, "output", None)
        if not isinstance(output, str) or not output.startswith("Content from "):
            continue
        tool_args = getattr(tool_call, "tool_args", None)
        if not isinstance(tool_args, dict):
            continue
        url = tool_args.get("url")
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
        tool_args = getattr(tool_call, "tool_args", None)
        if not isinstance(tool_args, dict):
            continue
        query = tool_args.get("q")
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

    seed = get_research_seed(wind_farm_id)
    if seed is None:
        return make_error_report(wf_id, f"Wind farm {wf_id} not found in database.", model_name)

    prompt = build_prompt(seed)

    if dry_run:
        logger.info("DRY RUN — prompt built for wind farm %s (%d chars)", seed.name, len(prompt))
        print(prompt)
        return make_error_report(wf_id, "Dry run — no research performed.", model_name)

    try:
        import trajectorykit.agent as tk_agent  # type: ignore[import-untyped]
        import trajectorykit.tool_store as tk_tools  # type: ignore[import-untyped]
        from trajectorykit import dispatch  # type: ignore[import-untyped]

        api_url = _resolve_api_url(config)
        if _is_ollama_api_url(api_url):
            _ensure_ollama_ready(model_name, api_url)
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        active_prompt = prompt
        result: dict[str, Any] | None = None
        report: WindFarmResearchReport | None = None
        best_candidate_report: WindFarmResearchReport | None = None
        best_candidate_audit: QualityAuditResult | None = None

        for attempt, attempt_cfg in enumerate(attempt_plan, start=1):
            active_turn_length = int(attempt_cfg["turn_length"])
            active_temperature = float(attempt_cfg["temperature"])
            active_max_tokens = int(attempt_cfg["max_tokens"])
            reasoning_effort = attempt_cfg.get("reasoning_effort")

            with _override_agent_runtime(
                tk_agent,
                model_name=model_name,
                api_url=api_url,
                api_key=api_key,
            ), _patch_custom_tools(tk_tools, tk_agent=tk_agent):
                logger.info(
                    (
                        "Dispatching research for %s (id=%s) via TrajectoryKit [%s, model=%s, attempt=%d, "
                        "turn_length=%d, temperature=%.2f, max_tokens=%d]…"
                    ),
                    seed.name,
                    wf_id,
                    resolved_config.name,
                    model_name,
                    attempt,
                    active_turn_length,
                    active_temperature,
                    active_max_tokens,
                )

                result = dispatch(
                    **_build_dispatch_kwargs(
                        dispatch,
                        user_input=active_prompt,
                        turn_length=active_turn_length,
                        verbose=verbose,
                        max_tokens=active_max_tokens,
                        temperature=active_temperature,
                        reasoning_effort=reasoning_effort if isinstance(reasoning_effort, str) else None,
                    )
                )

            trace_path = _maybe_save_trace(result, wf_id)
            evidence = _build_evidence(result, trace_path)
            raw_response = result.get("final_response", "").strip()
            trace = result.get("trace")
            guidance_report: WindFarmResearchReport | None = None

            if raw_response:
                try:
                    guidance_report = normalize_report(
                        _extract_json(raw_response),
                        wf_id,
                        model_name,
                        seed=seed,
                        evidence=evidence,
                    )
                except json.JSONDecodeError:
                    guidance_report = None

            if not raw_response:
                if attempt < len(attempt_plan):
                    logger.warning(
                        "Research attempt %d for wind farm %s returned no final response. Retrying.",
                        attempt,
                        wf_id,
                    )
                    active_prompt = build_prompt(
                        seed,
                        compact_seed=True,
                        extra_instructions=_make_retry_prompt(
                            trace=trace,
                            report=guidance_report,
                            seed=seed,
                            min_fetched_pages=min_web_fetches,
                        ),
                    )
                    continue
                if best_candidate_report is not None and best_candidate_audit is not None:
                    logger.warning(
                        "Returning the best previously audited draft for wind farm %s after a later retry produced no final response.",
                        wf_id,
                    )
                    report = _apply_quality_audit(best_candidate_report, best_candidate_audit)
                    break
                return make_error_report(
                    wf_id,
                    "TrajectoryKit returned no final response after attempting required web verification.",
                    model_name,
                    evidence=evidence,
                )

            if trace is None or not _has_required_web_verification(trace):
                if attempt < len(attempt_plan):
                    logger.warning(
                        "Research attempt %d for wind farm %s did not produce any successful page fetches. Retrying.",
                        attempt,
                        wf_id,
                    )
                    active_prompt = build_prompt(
                        seed,
                        compact_seed=True,
                        extra_instructions=_make_retry_prompt(
                            trace=trace,
                            report=guidance_report,
                            seed=seed,
                            min_fetched_pages=min_web_fetches,
                        ),
                    )
                    continue
                if best_candidate_report is not None and best_candidate_audit is not None:
                    logger.warning(
                        "Returning the best previously audited draft for wind farm %s after a later retry failed the fetch requirement.",
                        wf_id,
                    )
                    report = _apply_quality_audit(best_candidate_report, best_candidate_audit)
                    break
                return make_error_report(
                    wf_id,
                    (
                        "Research completed without using search_web plus enough successful fetch_webpage calls "
                        f"to satisfy the {min_web_fetches}-page web verification requirement."
                    ),
                    model_name,
                    evidence=evidence,
                )

            candidate_report = guidance_report or normalize_report(
                _extract_json(raw_response),
                wf_id,
                model_name,
                seed=seed,
                evidence=evidence,
            )
            audit = _audit_report(candidate_report, trace, seed, min_fetched_pages=min_web_fetches)
            if best_candidate_audit is None or _audit_score(audit) < _audit_score(best_candidate_audit):
                best_candidate_report = candidate_report
                best_candidate_audit = audit
            logger.info(
                "Quality audit for wind farm %s after attempt %d: %d blocking, %d warning. %s",
                wf_id,
                attempt,
                len(audit.blocking_findings),
                len(audit.warning_findings),
                _format_key_field_metrics(candidate_report),
            )

            if audit.needs_retry() and attempt < len(attempt_plan):
                logger.warning(
                    "Research attempt %d for wind farm %s failed the quality audit. Retrying with targeted verifier guidance.",
                    attempt,
                    wf_id,
                )
                active_prompt = build_prompt(
                    seed,
                    compact_seed=True,
                    extra_instructions=_make_audit_retry_prompt(candidate_report, audit, seed),
                )
                continue
            report = _apply_quality_audit(candidate_report, audit)
            break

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
