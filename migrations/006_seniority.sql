-- Seniority level and minimum years of experience, extracted from title and
-- description by app/ingest/seniority.py (recomputed for every row on each ingest).

ALTER TABLE jobs
    ADD COLUMN IF NOT EXISTS seniority     TEXT NOT NULL DEFAULT 'unknown',
    ADD COLUMN IF NOT EXISTS min_years_exp INTEGER;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'jobs_seniority_level') THEN
        ALTER TABLE jobs ADD CONSTRAINT jobs_seniority_level
            CHECK (seniority IN ('intern', 'entry', 'mid', 'senior', 'staff_plus', 'unknown'));
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'jobs_min_years_range') THEN
        ALTER TABLE jobs ADD CONSTRAINT jobs_min_years_range
            CHECK (min_years_exp IS NULL OR min_years_exp BETWEEN 0 AND 30);
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS jobs_active_seniority ON jobs (seniority) WHERE is_active;
