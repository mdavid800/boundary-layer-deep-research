# TrajectoryKit Usage Audit for Boundary Layer Wind Farm Research

## Scope

This audit checks how `boundary-layer-deep-research` currently uses `trajectorykit` and identifies additional features that can improve alignment with TrajectoryKit's documented workflow and capabilities.

## Current Integration Summary

The project currently uses TrajectoryKit through the public `dispatch(...)` API in `run_research`.

### What is implemented well

1. **Core dispatch usage is correct and simple**
   - Uses `from trajectorykit import dispatch` and executes a bounded turn loop.
   - Passes `user_input`, `turn_length`, and optional verbose output.

2. **Config-driven model routing is in place**
   - Uses YAML configs for cloud and local modes.
   - Patches TrajectoryKit model endpoint/name at runtime to match project config.

3. **Tool extension strategy is sensible**
   - Keeps TrajectoryKit built-in search when `SERP_API_KEY` exists.
   - Adds fallback search backends (SearXNG, DuckDuckGo).
   - Registers a custom `fetch_webpage` tool and patches dispatch so the agent can read full pages.

4. **Prompt design is domain-specific and structured**
   - Enforces strict JSON schema output.
   - Requires per-field source URLs and issue coding.
   - Explicitly instructs deeper verification for hard-to-verify fields.

## Gaps vs. TrajectoryKit capability

Based on TrajectoryKit README and public API examples, there are additional capabilities available that are not yet fully leveraged.

### 1) Trace artifacts are available but were not being persisted by this package

TrajectoryKit returns a `trace` object and recommends saving traces for transparency/reproducibility.

- Added in this repo: optional trace saving via env var `RESEARCH_SAVE_TRACE`.
- When enabled, each run now calls `trace.save()` and logs artifact location.

Why this matters for Boundary Layer:
- This directly supports your next phase: **evidence for each wind farm research run**.
- Trace files provide a timeline of searches, tool calls, and synthesis decisions.

### 2) Limited use of advanced dispatch options

The integration currently uses only a subset of dispatch controls.

Potentially useful options from TrajectoryKit public API include:
- `config_path` loading from dispatch level (if delegating config ownership to TrajectoryKit)
- per-run token/temperature tuning (`max_tokens`, `temperature`)
- model override at call-time (`model`)
- reasoning effort tuning (`reasoning_effort`) where model/provider supports it

Current approach (external monkey-patching of `trajectorykit.config` and `trajectorykit.agent`) works, but is tightly coupled to internal module behavior.

### 3) Verification pipeline / multi-stage refinement not integrated

TrajectoryKit docs describe richer workflows (verification, spot-check/citation phases, post-processing chain for final quality). The current package has its own schema validation and normalization but does not yet invoke a comparable explicit multi-stage verifier.

### 4) No first-class evidence linkage in report schema yet

The report output includes `field_sources` and `source_urls`, but not a dedicated `trace_path` / `trace_id` / `evidence_bundle_id` field to connect each report row to raw execution artifacts.

## Recommendations (prioritized)

1. **Now (low risk): operationalize trace capture**
   - Keep `RESEARCH_SAVE_TRACE=true` in research environments.
   - Persist trace path/ID in your datastore for each wind farm report.

2. **Next: add explicit evidence fields to report model**
   - Add `evidence` block, e.g.:
     - `trace_path`
     - `trace_created_at`
     - `tool_call_count`
     - `fetched_urls`

3. **Then: reduce monkey-patching reliance**
   - Prefer stable public dispatch parameters where possible.
   - Keep monkey patches only for custom tool behavior that cannot be configured cleanly.

4. **Quality stage:** introduce a second-pass verifier
   - Add a post-generation audit pass for citation sufficiency, recency checks, and claim/source consistency.
   - This can be inspired by TrajectoryKit verification stages without requiring full benchmark pipeline adoption.

5. **Prompt and config tuning experiments**
   - Compare turn budgets and reasoning effort per provider.
   - Measure impact on missing key fields (`hub_height_m`, `mec_mw`, rotor diameter).

## Practical checklist for “developer-guideline closeness”

- [x] Use TrajectoryKit `dispatch` API.
- [x] Keep config-driven operation.
- [x] Use tool calling and web retrieval.
- [x] Produce structured outputs with source grounding.
- [~] Save and retain full trace artifacts (now available; must be enabled operationally).
- [ ] Add explicit multi-stage verification/refinement loop.
- [ ] Add first-class evidence linkage in persisted report schema.

## External references

- TrajectoryKit repository: https://github.com/KabakaWilliam/trajectorykit
- README usage example (`dispatch` + `trace.save()`): https://github.com/KabakaWilliam/trajectorykit#programmatic-use
