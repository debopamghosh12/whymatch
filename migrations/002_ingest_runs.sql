-- One row per nightly ingest run.

CREATE TABLE IF NOT EXISTS ingest_runs (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    fetched      INTEGER     NOT NULL DEFAULT 0 CHECK (fetched >= 0),
    inserted     INTEGER     NOT NULL DEFAULT 0 CHECK (inserted >= 0),
    updated      INTEGER     NOT NULL DEFAULT 0 CHECK (updated >= 0),
    deactivated  INTEGER     NOT NULL DEFAULT 0 CHECK (deactivated >= 0),
    embedded     INTEGER     NOT NULL DEFAULT 0 CHECK (embedded >= 0),
    errors       TEXT[]      NOT NULL DEFAULT '{}',

    CONSTRAINT ingest_runs_finish_order CHECK (finished_at IS NULL OR finished_at >= started_at)
);

CREATE INDEX IF NOT EXISTS ingest_runs_started_at ON ingest_runs (started_at DESC);
