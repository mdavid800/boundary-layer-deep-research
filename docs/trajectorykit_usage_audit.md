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

5. **Trace evidence is now first-class in the report model**
   - Reports now include an `evidence` block with trace path, trace creation time, tool-call counts, and fetched URLs.
   - The persistence layer stores that evidence alongside the normalized report.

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

The integration still uses only a subset of dispatch controls, but now routes supported runtime controls through the public `dispatch(...)` signature where possible.

Potentially useful options from TrajectoryKit public API include:
- per-run token/temperature tuning (`max_tokens`, `temperature`)
- reasoning effort tuning (`reasoning_effort`) where model/provider supports it (not exposed by current `dispatch` API)

Current approach now keeps runtime overrides scoped to `trajectorykit.agent` for model/API routing and auth, plus custom tool wiring for `fetch_webpage`. That is still a patch-based integration, but the patch surface is narrower and tied to places TrajectoryKit 0.1.0 does not expose publicly.

### 3) Verification pipeline / multi-stage refinement not integrated

TrajectoryKit docs describe richer workflows (verification, spot-check/citation phases, post-processing chain for final quality). The current package has its own schema validation and normalization but does not yet invoke a comparable explicit multi-stage verifier.

### 4) Evidence linkage is now available, but could grow further later

The report output now includes a dedicated `evidence` block linking each report to its TrajectoryKit trace path, trace timestamp, tool-call count, and fetched URLs. A future enhancement could add a stable `trace_id` / `evidence_bundle_id` if cross-system joins become important.

## Recommendations (prioritized)

1. **Now (low risk): operationalize trace capture**
   - Keep `RESEARCH_SAVE_TRACE=true` in research environments.
   - Persist trace path/ID in your datastore for each wind farm report.

2. **Completed: add explicit evidence fields to report model**
   - Add `evidence` block, e.g.:
     - `trace_path`
     - `trace_created_at`
     - `tool_call_count`
     - `fetched_urls`

3. **Completed: reduce monkey-patching reliance**
   - Prefer stable public dispatch parameters where possible.
   - Keep monkey patches only for custom tool behavior that cannot be configured cleanly.

4. **Completed: quality stage with a second-pass verifier**
   - Add a post-generation audit pass for citation sufficiency, recency checks, and claim/source consistency.
   - This can be inspired by TrajectoryKit verification stages without requiring full benchmark pipeline adoption.

5. **Partially completed: prompt/config tuning surface**
   - Added configurable retry turn budgets / temperatures / max tokens so provider experiments can be run from config.
   - Added audit metrics around key missing fields (`hub_height_m`, `mec_mw`, rotor diameter) so tuning impact is visible in logs and traces.
   - Cross-provider comparisons still need to be run operationally.

## Practical checklist for “developer-guideline closeness”

- [x] Use TrajectoryKit `dispatch` API.
- [x] Keep config-driven operation.
- [x] Use tool calling and web retrieval.
- [x] Produce structured outputs with source grounding.
- [~] Save and retain full trace artifacts (now available; must be enabled operationally).
- [x] Add first-class evidence linkage in persisted report schema.
- [x] Narrow runtime patching to model/auth overrides plus custom tool wiring.
- [x] Add explicit multi-stage verification/refinement loop.

## External references

- TrajectoryKit repository: https://github.com/KabakaWilliam/trajectorykit
- README usage example (`dispatch` + `trace.save()`): https://github.com/KabakaWilliam/trajectorykit#programmatic-use
