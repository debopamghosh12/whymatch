-- Why a request failed ('quota' = every LLM's daily quota was used up: not the user's fault,
-- not counted against their on-demand limit), and a log of every LLM call for usage reports.
ALTER TABLE match_requests ADD COLUMN IF NOT EXISTS fail_reason TEXT;

CREATE TABLE IF NOT EXISTS llm_calls (
    id                 BIGSERIAL   PRIMARY KEY,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    provider           TEXT        NOT NULL,
    model              TEXT        NOT NULL,
    step               TEXT,                 -- rerank | agent | resume
    user_id            BIGINT      REFERENCES users(id) ON DELETE SET NULL,
    prompt_tokens      INTEGER,
    completion_tokens  INTEGER,
    ok                 BOOLEAN     NOT NULL,
    error_kind         TEXT,                 -- quota | http | transport
    latency_ms         INTEGER
);
CREATE INDEX IF NOT EXISTS llm_calls_created_at_idx ON llm_calls (created_at);
