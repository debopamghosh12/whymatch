-- Jobs ingested from external sources.
-- Every statement must be idempotent (IF NOT EXISTS).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source         TEXT        NOT NULL,
    source_job_id  TEXT        NOT NULL,
    company        TEXT        NOT NULL,
    title          TEXT        NOT NULL,
    location       TEXT,
    is_remote      BOOLEAN     NOT NULL DEFAULT FALSE,
    description    TEXT        NOT NULL,
    url            TEXT,
    posted_at      TIMESTAMPTZ,
    first_seen_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    is_active      BOOLEAN     NOT NULL DEFAULT TRUE,
    content_hash   TEXT        NOT NULL,
    duplicate_of   BIGINT      REFERENCES jobs (id) ON DELETE SET NULL,
    ghost_score    REAL,
    ghost_reasons  TEXT[]      NOT NULL DEFAULT '{}',
    embedding      vector(384),
    tsv            tsvector GENERATED ALWAYS AS (
                       setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                       setweight(to_tsvector('english', coalesce(description, '')), 'B')
                   ) STORED,

    CONSTRAINT jobs_source_job_uq   UNIQUE (source, source_job_id),
    CONSTRAINT jobs_ghost_score_rng CHECK (ghost_score IS NULL OR ghost_score BETWEEN 0 AND 1),
    CONSTRAINT jobs_not_self_dup    CHECK (duplicate_of IS NULL OR duplicate_of <> id),
    CONSTRAINT jobs_seen_order      CHECK (last_seen_at >= first_seen_at)
);

-- Keyword search.
CREATE INDEX IF NOT EXISTS jobs_tsv_gin ON jobs USING gin (tsv);

-- Semantic search; query with the cosine operator: ORDER BY embedding <=> $1.
CREATE INDEX IF NOT EXISTS jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);

-- Cross-source duplicate detection.
CREATE INDEX IF NOT EXISTS jobs_content_hash ON jobs (content_hash);

-- Active-only lookups, e.g. "deactivate jobs from <source> not seen since this run started".
CREATE INDEX IF NOT EXISTS jobs_active_source_seen ON jobs (source, last_seen_at) WHERE is_active;
