-- Migration: Create windfarm_research_reports table
-- Run against your Supabase database to enable research report storage.

CREATE TABLE IF NOT EXISTS public.windfarm_research_reports (
    id              uuid        DEFAULT gen_random_uuid() PRIMARY KEY,
    wind_farm_id    bigint      NOT NULL,
    classification  text        NOT NULL,
    confidence      text        NOT NULL,
    verification_summary text   NOT NULL,

    -- Verified fields (expanded)
    verified_status                     text,
    verified_stakeholders               text[]      DEFAULT '{}',
    verified_capacity_mw                numeric,
    verified_mec_mw                     numeric,
    verified_n_turbines                 integer,
    verified_turbine_model              text,
    verified_turbine_oem                text,
    verified_turbine_rated_power_mw     numeric,
    verified_turbine_rotor_diameter_m   numeric,
    verified_hub_height_m               numeric,
    verified_foundation_type            text,
    verified_fully_commissioned_date    date,

    -- Structured data
    issues              jsonb   NOT NULL DEFAULT '[]',
    recent_developments jsonb   NOT NULL DEFAULT '[]',
    source_urls         text[]  NOT NULL DEFAULT '{}',

    -- Model metadata
    model_provider  text        NOT NULL,
    model_name      text        NOT NULL,
    generated_at    timestamptz NOT NULL DEFAULT now(),
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- Only one report per wind farm (upsert replaces on re-run)
CREATE UNIQUE INDEX IF NOT EXISTS idx_research_reports_wind_farm
    ON public.windfarm_research_reports (wind_farm_id);

-- Index for looking up reports by classification
CREATE INDEX IF NOT EXISTS idx_research_reports_classification
    ON public.windfarm_research_reports (classification);

-- Index for looking up reports by confidence
CREATE INDEX IF NOT EXISTS idx_research_reports_confidence
    ON public.windfarm_research_reports (confidence);

COMMENT ON TABLE public.windfarm_research_reports IS
    'AI-generated deep research reports verifying and enriching wind farm records.';
