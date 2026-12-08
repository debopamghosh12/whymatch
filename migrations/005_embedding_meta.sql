-- Which model (and job-text version) produced jobs.embedding, and when.
-- A row whose embedding_model differs from the current one is re-embedded,
-- so switching models or changing the embedded text re-embeds everything.

ALTER TABLE jobs
    ADD COLUMN IF NOT EXISTS embedding_model TEXT,
    ADD COLUMN IF NOT EXISTS embedded_at     TIMESTAMPTZ;

-- Fast lookup of the common case: active, non-repost jobs with no embedding yet.
CREATE INDEX IF NOT EXISTS jobs_needs_embedding ON jobs (id)
    WHERE is_active AND duplicate_of IS NULL AND embedding IS NULL;
