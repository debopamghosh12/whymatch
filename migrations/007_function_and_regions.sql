-- Job function (from title + ATS department/team), the raw department text, and the
-- remote regions a location names ("Remote, APAC" -> {apac}). Derived columns are
-- recomputed for every row on each ingest (app/ingest/pipeline.py: _classify_jobs).

ALTER TABLE jobs
    ADD COLUMN IF NOT EXISTS department     TEXT,
    ADD COLUMN IF NOT EXISTS job_function   TEXT NOT NULL DEFAULT 'other',
    ADD COLUMN IF NOT EXISTS remote_regions TEXT[];

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'jobs_job_function_value') THEN
        ALTER TABLE jobs ADD CONSTRAINT jobs_job_function_value
            CHECK (job_function IN ('engineering', 'data_ml', 'product', 'design', 'recruiting',
                                    'sales', 'marketing', 'ops', 'support', 'other'));
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS jobs_active_function ON jobs (job_function) WHERE is_active;
