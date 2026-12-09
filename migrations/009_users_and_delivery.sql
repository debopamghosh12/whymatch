-- Telegram users, their profiles, the match request queue, delivered matches and the
-- agent's short memory. Everything hangs off users with ON DELETE CASCADE, so /delete
-- is one DELETE (plus the user's match_runs / rerank cache rows, see app/bot/store.py).

CREATE TABLE IF NOT EXISTS users (
    id                BIGSERIAL   PRIMARY KEY,
    telegram_chat_id  BIGINT      NOT NULL UNIQUE,
    name              TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_active_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    paused            BOOLEAN     NOT NULL DEFAULT false,
    consent_at        TIMESTAMPTZ,
    state             JSONB       NOT NULL DEFAULT '{}'  -- onboarding / edit step in progress
);

CREATE TABLE IF NOT EXISTS profiles (
    user_id      BIGINT      PRIMARY KEY REFERENCES users (id) ON DELETE CASCADE,
    profile      JSONB       NOT NULL,  -- app.profile.Profile
    resume_text  TEXT,
    version      INT         NOT NULL DEFAULT 1,  -- +1 on every change
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS match_requests (
    id            BIGSERIAL   PRIMARY KEY,
    user_id       BIGINT      NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    kind          TEXT        NOT NULL CHECK (kind IN ('on_demand', 'nightly')),
    status        TEXT        NOT NULL DEFAULT 'queued'
                              CHECK (status IN ('queued', 'running', 'done', 'failed')),
    run_after     TIMESTAMPTZ NOT NULL DEFAULT now(),  -- nightly: the morning delivery time
    attempts      INT         NOT NULL DEFAULT 0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at    TIMESTAMPTZ,
    finished_at   TIMESTAMPTZ,
    error         TEXT,
    run_id        BIGINT,     -- match_runs.id of the engine run
    profile_hash  TEXT,       -- profile used, so /delete can clear its rerank cache rows
    delivered     INT         -- matches sent
);

CREATE INDEX IF NOT EXISTS match_requests_queued ON match_requests (run_after, id) WHERE status = 'queued';
CREATE INDEX IF NOT EXISTS match_requests_user ON match_requests (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS delivered_matches (
    id            BIGSERIAL   PRIMARY KEY,
    user_id       BIGINT      NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    job_id        BIGINT      NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    run_id        BIGINT,
    request_id    BIGINT      REFERENCES match_requests (id) ON DELETE SET NULL,
    delivered_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    details       JSONB       NOT NULL DEFAULT '{}',  -- what we sent: fit, reasons, concerns
    feedback      TEXT        CHECK (feedback IN ('up', 'down')),
    feedback_at   TIMESTAMPTZ,
    UNIQUE (user_id, job_id)  -- never send the same job to a user twice
);

CREATE INDEX IF NOT EXISTS delivered_matches_user ON delivered_matches (user_id, delivered_at DESC);

CREATE TABLE IF NOT EXISTS agent_memory (
    user_id     BIGINT      PRIMARY KEY REFERENCES users (id) ON DELETE CASCADE,
    turns       JSONB       NOT NULL DEFAULT '[]',  -- last ~10 turns: [{"role", "text"}]
    summary     TEXT        NOT NULL DEFAULT '',    -- rolling summary of older turns
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
