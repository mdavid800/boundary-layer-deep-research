-- Migration: add provenance metadata to windfarm_research_reports
-- Safe to run after the original table migration.

ALTER TABLE public.windfarm_research_reports
    ADD COLUMN IF NOT EXISTS field_sources jsonb NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS evidence jsonb NOT NULL DEFAULT '{}'::jsonb;

COMMENT ON COLUMN public.windfarm_research_reports.field_sources IS
    'Per-field source attribution with windfarm/turbine DB match flags.';

COMMENT ON COLUMN public.windfarm_research_reports.evidence IS
    'Execution evidence linking a report to TrajectoryKit traces and fetched URLs.';
