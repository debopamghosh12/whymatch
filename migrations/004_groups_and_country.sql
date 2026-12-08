-- Multi-location grouping and country.
--   group_id: active listings with identical content posted within ~14 days of each
--             other (usually one role advertised in several cities). Shown as one card.
--             Points at the group's oldest member; NULL when the job stands alone.
--   country:  ISO 3166-1 alpha-2 code, from the ATS when available, else inferred
--             from the location text.

ALTER TABLE jobs
    ADD COLUMN IF NOT EXISTS group_id BIGINT REFERENCES jobs (id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS country  TEXT;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'jobs_country_iso2') THEN
        ALTER TABLE jobs ADD CONSTRAINT jobs_country_iso2 CHECK (country ~ '^[A-Z]{2}$');
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS jobs_group_id ON jobs (group_id) WHERE group_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS jobs_active_country ON jobs (country) WHERE is_active;

ALTER TABLE ingest_runs
    ADD COLUMN IF NOT EXISTS grouped INTEGER NOT NULL DEFAULT 0 CHECK (grouped >= 0);
