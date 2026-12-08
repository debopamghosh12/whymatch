-- LLM re-rank results per (profile, job, prompt version), and one row per match run
-- with its grounding stats. See app/matching/.

CREATE TABLE IF NOT EXISTS llm_rerank_cache (
    profile_hash      TEXT        NOT NULL,
    job_id            BIGINT      NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    prompt_version    TEXT        NOT NULL,
    job_content_hash  TEXT        NOT NULL,  -- a changed job description is a cache miss
    model             TEXT        NOT NULL,
    result            JSONB       NOT NULL,  -- the LLM's assessment, before grounding
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (profile_hash, job_id, prompt_version)
);

CREATE TABLE IF NOT EXISTS match_runs (
    id              BIGSERIAL   PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    profile_hash    TEXT        NOT NULL,
    prompt_version  TEXT        NOT NULL,
    model           TEXT        NOT NULL,
    query_text      TEXT        NOT NULL,
    job_ids         BIGINT[]    NOT NULL DEFAULT '{}',  -- the returned matches, best first
    stats           JSONB       NOT NULL                -- grounding + pipeline counters
);

CREATE INDEX IF NOT EXISTS match_runs_profile ON match_runs (profile_hash, created_at DESC);
