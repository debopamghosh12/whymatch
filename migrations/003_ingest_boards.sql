-- Track which board (e.g. "greenhouse:stripe") a job came from, so a successful
-- fetch of one board can deactivate only that board's missing jobs.

ALTER TABLE jobs ADD COLUMN IF NOT EXISTS board TEXT;

CREATE INDEX IF NOT EXISTS jobs_active_board_seen ON jobs (board, last_seen_at) WHERE is_active;

ALTER TABLE ingest_runs
    ADD COLUMN IF NOT EXISTS boards_ok     INTEGER NOT NULL DEFAULT 0 CHECK (boards_ok >= 0),
    ADD COLUMN IF NOT EXISTS boards_failed INTEGER NOT NULL DEFAULT 0 CHECK (boards_failed >= 0),
    ADD COLUMN IF NOT EXISTS duplicates    INTEGER NOT NULL DEFAULT 0 CHECK (duplicates >= 0);
