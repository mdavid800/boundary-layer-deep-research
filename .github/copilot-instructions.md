# Copilot instructions for `boundary-layer-deep-research`

## Commands

| Task | Command | Notes |
| --- | --- | --- |
| Install runtime deps | `python -m pip install -e .` | Registers the `bl-research` console script from `pyproject.toml`. |
| Install dev deps | `python -m pip install -e ".[dev]"` | Needed before running `pytest` or `ruff`. |
| Show CLI commands | `python -m boundary_layer_research.cli --help` | Works from the repo with `PYTHONPATH=src`, or use `bl-research --help` after editable install. |
| Lint | `python -m ruff check src` | `ruff` is declared in the `dev` extra; there is no repo-specific Ruff config section yet. |
| Run full test suite | `python -m pytest` | `pytest` is declared in the `dev` extra and the repo includes committed regression tests under `tests\`. |
| Run one test | `python -m pytest path\to\test_file.py::test_name` | Use pytest node IDs for targeted runs when tests are added. |
| Run one research job safely | `bl-research single <wind_farm_id> --dry-run --no-persist` | Builds the research prompt without calling the model or writing to Postgres. |
| Run a batch safely | `bl-research batch --ids 1,2,3 --dry-run --no-persist` | Useful for prompt/debug work without persistence. |

## High-level architecture

- This is a Python CLI package centered on `src\boundary_layer_research\cli.py`. `single`, `batch`, and `show` are the only entry points; `single` exits with code `1` when a non-dry-run report comes back with `low` confidence.
- The main runtime flow is: **fetch seed data from Postgres** in `seed.py` → **build category prompts** in `prompt.py` → **run sequential TrajectoryKit category passes with patched search/fetch tools** in `runner.py` → **merge/synthesize and normalize the final report** in `schema.py` / `runner.py` → **upsert the result to `windfarm_research_reports`** in `store.py`.
- `runner.py` is the integration layer. It resolves config with this priority: explicit `--config` path, then provider alias (`openrouter`/`cloud` vs `local`/`ollama`/`vllm`), then `RESEARCH_LLM_PROVIDER`, then the cloud default. Configured model names win by default; use `RESEARCH_LOCAL_MODEL` to override the local/Ollama model for a run (for example `gemma4:e4b` as a fallback). The YAML files in `configs\` point TrajectoryKit at the orchestrator/worker prompt files in `prompts\`.
- Persistence assumes a Supabase/Postgres database. `seed.py` reads the research seed from `windfarm_database` plus a fuzzy name match into `turbine_database`; `migrations\001_create_research_reports.sql` creates the destination table used by `store.py`.

## Key conventions

- `schema.py` is the authoritative contract for report shape and canonical values. Keep its literals and field names aligned with `prompt.py`, the category-pass merge logic in `runner.py`, `prompts\orchestrator.md`, and the storage columns in `store.py`/the SQL migration when changing classifications, statuses, issue codes, or verified fields.
- The model is expected to return strict JSON, but the repo does not trust it directly. `normalize_report()` coerces statuses, dates, issue codes, and field types, and `make_error_report()` is the standard failure path when TrajectoryKit is missing, returns invalid JSON, or the run otherwise fails.
- Missing verified values are intentionally backfilled from the seed databases after model normalization. `normalize_report()` calls `_backfill_from_turbine_db()` and `_backfill_from_windfarm_db()`, and marks those values in `field_sources` with synthetic sources plus `matches_windfarm_db` / `matches_turbine_db` flags. When changing output behavior, preserve the distinction between **web-verified** values and **database fallbacks**.
- Field-level provenance is first-class in this repo. `field_sources` is not just a list of URLs; it is stored as structured metadata per verified field, and downstream consumers rely on the DB match flags as well as the source list.
- Search is patched at runtime rather than configured statically. `runner.py` reads the optional `search:` config block (or `RESEARCH_SEARCH_PROVIDER`) and, in `auto` mode, prefers SerpAPI when `SERPAPI_API_KEY` or legacy `SERP_API_KEY` is set, otherwise uses SearXNG via `search.searxng_url` / `SEARXNG_URL` or localhost auto-detection, and finally DuckDuckGo/Bing fallbacks. It also registers a custom `fetch_webpage` tool so the model can read full pages instead of relying only on search snippets.
- The default research strategy is now a **category pipeline** (`overview`, `turbine_specs`, `hub_height`, `grid_export`, `synthesis`) rather than one monolithic prompt. On cloud APIs the runner can execute the independent evidence passes (`turbine_specs`, `hub_height`, `grid_export`) in parallel subprocesses after `overview`, but local APIs remain sequential. Keep field ownership explicit when editing this flow so hard fields like `hub_height_m` and `mec_mw` stay isolated.
- Database access conventions live in `seed.py`: connection strings come from `DATABASE_URL`, `POSTGRES_URL`, or `DIRECT_URL`, and table names default to `windfarm_database` / `turbine_database` unless overridden by `WINDFARM_TABLE` / `TURBINE_TABLE`.

## Relevant MCP servers

- A Supabase/Postgres MCP server is useful here because most debugging and verification work depends on inspecting `windfarm_database`, `turbine_database`, and `windfarm_research_reports` directly.
- When MCP database access is available, prefer querying the live seed rows and stored reports over writing temporary inspection scripts. This is especially helpful when checking fuzzy turbine matches, report persistence, and whether a value came from web verification or DB backfill.
