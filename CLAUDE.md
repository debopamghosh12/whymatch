# WhyMatch

A job matching engine that explains every match.

## Product brief

- A user describes what they want: role, stack, location, minimum pay, dealbreakers.
- Every night we ingest fresh jobs. For each user we send the **top 3 matches**, each with
  **2-3 reasons that quote exact lines from the job description**.
- An **eval harness** measures ranking quality and whether reasons are grounded
  (every quoted line must appear verbatim in the source job description).

## Stack

- Python 3.12, FastAPI
- Postgres 16 + pgvector, psycopg 3 (no ORM unless we decide otherwise)
- sentence-transformers, model `BAAI/bge-small-en-v1.5` (384-dim embeddings)
- Docker Compose for local Postgres and the app
- pytest
- LLM: Gemini or Groq free tier, behind one small interface (`LLMClient`) so the
  provider can be swapped via config. No provider SDK is imported outside its adapter.

## Hard rules

1. **NEVER run `git commit`, `git push`, or create PRs.** The user commits manually.
   Staging/inspecting (`git status`, `git diff`) is fine.
2. **Never add `Co-Authored-By` or any AI attribution anywhere**: not in code, comments,
   docs, commit message suggestions, or file headers.
3. **Every feature ships with pytest tests.** Tests must run **fully offline**:
   - no model downloads (never load real sentence-transformers weights in tests),
   - no network calls (no LLM APIs, no job sources),
   - use fakes: a deterministic fake embedder, a fake LLM client, fixture job data.
   - DB tests may use the Compose Postgres, but must be marked (`@pytest.mark.db`) and
     skipped cleanly when it isn't available; pure unit tests must not need it.
4. **Secrets live in `.env` only** (never committed, listed in `.gitignore`).
   Keep `.env.example` up to date with every variable, using placeholder values.

## Design conventions

- External dependencies sit behind small interfaces (Protocols) with a real
  implementation and a fake: `Embedder`, `LLMClient`, `JobSource`, `Notifier`.
  Wire real vs fake via config / dependency injection, not `if TESTING` branches.
- Grounding is enforced in code, not trusted from the LLM: reasons whose quotes
  don't match the job text verbatim (after whitespace normalisation) are dropped.
- Hard filters (location, min pay, dealbreakers) run before vector ranking.
- Config via environment variables, loaded in one settings module.

## Commands

Layout: `app/` (FastAPI app, config, db, migrate), `migrations/` (schema), `scripts/`,
`tests/`. Runtime deps in `requirements.txt`, test deps in `requirements-dev.txt`.

Schema changes: add a new `migrations/NNN_name.sql` (next number, idempotent,
`IF NOT EXISTS` everywhere). Never edit an applied migration: the runner checksums
them and refuses to run. `db/schema.sql` only creates the extension on first DB init.

Ports: the compose DB is published on host port **5433** (`DB_PORT`), because a local
Windows Postgres owns 5432. Host-side `DATABASE_URL` uses `localhost:5433`; inside the
compose network the api still reaches it at `db:5432`.

```bash
docker compose up -d --build     # db (pgvector) on :5433 + api on :8000
pytest -m "not db"               # offline tests
pytest -m db                     # tests that need the Compose DB
python scripts/migrate.py        # apply pending migrations (uses DATABASE_URL)
python scripts/check_boards.py [--prune]                     # live: job counts per board; --prune drops 404s
python scripts/ingest.py [--source greenhouse] [--limit-boards N]  # live ingest into DATABASE_URL
```

Ingestion (`app/ingest/`): boards are listed in `config/companies.txt`
(`greenhouse:<token>`, `lever:<company>`, `ashby:<org>`). Ghost weights and thresholds
live only in `app/ingest/ghost.py`; repost/multi-location windows only in
`app/ingest/listings.py`; country rules in `app/ingest/geo.py`.
`python scripts/backfill.py` recomputes country/groups/reposts/ghost scores/display names without fetching.
Company display names: `jobs.company` stays as the source gave it (it is in `content_hash`);
`jobs.company_display` comes from `app/ingest/companies.py` (override map, then board-name suffixes
stripped). Search returns the display name; company rules compare `squash()`ed names.

Embeddings (`app/embeddings/`): `Embedder` protocol; `LocalEmbedder` (bge-small, lazy,
query prefix on queries only) or `FakeEmbedder`, chosen by `EMBED_BACKEND`. The embedded
text is `job_text()` in `app/embeddings/job_text.py`; bump `JOB_TEXT_VERSION` when it
changes (stored in `jobs.embedding_model`, so everything re-embeds).

```bash
python scripts/embed.py              # embed pending jobs (also runs after ingest.py unless --skip-embed)
python scripts/search.py "query"     # sanity-check semantic search
pytest --runslow -m slow             # real-model test (downloads bge-small once)
```

Retrieval (`app/retrieval/`): `hybrid_search` (one SQL query: filters, full-text + vector, RRF,
group collapse, company cap); `query.py` strips words the filters already cover.
`python scripts/query_bench.py` writes `evals/bench/<date>.md`.

Matching (`app/matching/`): `Profile` (`app/profile.py`) -> hybrid top 30 -> keyword
dealbreakers -> same-company near-duplicate collapse (`build_pool`) -> LLM re-rank top `RERANK_N` (12; worker: `RERANK_N_ON_DEMAND` 12, `RERANK_N_NIGHTLY` 16)
in batches of `RERANK_BATCH_SIZE` (5). `rerank_v4` = `prompts/rerank_v3.txt` wording (claims in 2nd person
< 15 words, concerns only for real profile conflicts) + focused job text (`focus.py`: requirement and
responsibility lines, about-us/benefits/EEO dropped, ~800 tokens) and titles without a repeated
"(City, Country)" (`app/display.py`); v1-v3 kept for comparison, `PROMPT_SPECS` in `engine.py`.
`rerank_v5` (not yet default; evaluate on dev first) = v4 + concern f) education eligibility (degree-level
or graduation-window restrictions the profile's Notes don't meet) and focused text that keeps who-may-apply
lines first (`focus_description(keep_eligibility=True)`). A batch
that fails after the client's JSON retry, or leaves jobs out, is re-run one job at a time (`rerank()`;
stats `batch_fallbacks`, `fallback_jobs`, `jobs_lost`, target 0). Groq gpt-oss models get strict
`json_schema` output (`app/llm/schema.py`, `STRICT_SCHEMA_MODELS` in `groq.py`); pydantic still validates.
Runs store the retrieval order in `stats.pool_ids`; `scripts/rerank_depth.py` reports where shown jobs
ranked. -> grounding (always against the full description)
(`grounding.py`: quotes must be in the description, fuzzy >= 0.9; boilerplate and section-heading
quotes dropped) with one re-ask -> top 3, at most 1 per company (retrieval keeps 2 per company).
Dealbreaker rules: phrase, `company:`, `title:`, `city:` (`dealbreakers.py`, shown to users via
`describe_dealbreaker`, e.g. "Not in Pune"). Fit < 5 is low_confidence: shown only to fill a top 3
with fewer than 3 confident matches. Low-fit jobs skip the re-ask: they would only ever be shown
as labelled fillers, and on Groq's 8k TPM free tier each re-ask costs a rate-limited call
(the first v2 run skipped 15 such re-asks). Grounding stats are reported for all jobs and shown jobs only.
Results cached in `llm_rerank_cache` by (profile_hash, job_id, prompt_version), read back only for the
model(s) of the current re-rank chain; new prompt wording or job text = new version. Nightly runs are
`incremental`: cached assessments of any pool job count, only uncached (new/changed) jobs in the first
`RERANK_N_NIGHTLY` go to the LLM, and no LLM call is made when there are none. LLM via `app/llm/`
(`LLM_PROVIDER`, REST adapters, no SDK); `get_llm(settings, step)`: `LLM_MODEL_<STEP>` > `LLM_MODEL` >
provider step default (Groq: re-rank `openai/gpt-oss-20b`, agent/resume `openai/gpt-oss-120b`); steps on one
model share a rate limiter (Groq limits are per model). Re-rank runs at temperature 0 with `LLM_SEED`
(Groq only). Every step is a `FallbackLLM` (`chain.py`, `step_chain`) over `LLM_<STEP>_FALLBACK_MODELS`
(`RERANK`/`AGENT`/`RESUME`; entries "model", "provider:model" or a bare provider; without a key skipped;
Gemini default `gemini-3.5-flash-lite`, 2.5-flash is gone for new keys). Agent/resume all out: the bot says
"I'm at capacity, try again in a few hours" (resume also offers the no-AI questions). Daily quotas: a 429 "per day" (Groq TPD/RPD, Gemini PerDay) raises `LLMQuotaExhausted` with no
retry, logs the full provider error, and the model is remembered as exhausted (on its limiter); the chain
moves to the next model; when all are out the run stops (answers so far are cached). Every call is logged
in `llm_calls` (step, user via `app/llm/usage.py` contextvar) when a `DbUsageRecorder` is passed (bot,
worker, demo); `scripts/llm_usage.py` reports it against `app/llm/quotas.py`. The limiter reserves
prompt + 1500 reply tokens per call, then settles to the reported usage; on the 8k TPM free tier
waiting for the token window, not LLM latency, is most of a match run's wall time.

Bot (`app/bot/`): `core.py` is Telegram-free (events in, `Response`s out; state in `users.state`);
`telegram_app.py` is the python-telegram-bot adapter (polling or webhook by `TELEGRAM_MODE`).
Nothing is stored before the consent button. Resume: pypdf -> contact details redacted -> one LLM
call (`prompts/resume_extract_v2.txt`; remote_ok null = ask the user before confirming). Free text -> `agent.py`: exactly one LLM call per message
(`prompts/agent_v2.txt`), at most one tool, tools run in code (explain_match shows the stored grounded
reasons, never new LLM text); last 10 turns + rolling summary in `agent_memory`, folded by that same call.
`/matches` -> `match_requests` queue (`queue.py`, claim = FOR UPDATE SKIP LOCKED, on-demand before
nightly, 3/day per user); `scripts/worker.py` loads the embedding model at start (`Worker.warm_up`), runs the engine with already-delivered jobs excluded
(nightly: incremental) and
sends via `Notifier`; `delivered_matches` is UNIQUE (user_id, job_id). `/delete` also removes the user's
match_runs and rerank cache rows. All re-rank quotas used up: on-demand request fails with
`fail_reason='quota'` (not counted in the 3/day), the user gets "I'm at capacity right now, I'll send your
matches in the morning" and a nightly request is queued; nightly requests retry later (`MAX_QUOTA_ATTEMPTS`). Tests: `tests/fakes/fake_telegram.py` (FakeChat) + `FakeNotifier`.

```bash
python scripts/bot.py                # terminal 1: the bot (needs TELEGRAM_BOT_TOKEN)
python scripts/worker.py [--once]    # terminal 2: computes and sends matches
python scripts/nightly.py [--skip-ingest] [--now]   # cron: ingest+embed, queue morning matches
python scripts/rerank_depth.py         # where past top-3 jobs ranked in retrieval (justifies RERANK_N)
python scripts/llm_usage.py [--hours 24]   # tokens per model / step / user, daily quota left
python scripts/capacity_sim.py --night 1|2 | --report   # users/day on free tiers (see evals/capacity/)
python scripts/match_demo.py [--only N] [--no-cache] [--prompt-version rerank_v1..v4] [--rerank-model M] [--rerank-n N] [-v]   # needs LLM_PROVIDER=gemini|groq + key
``` Source tests use saved JSON in `tests/fixtures/`
via `httpx.MockTransport`; pipeline tests use `tests/fakes/fake_source.py`.

Evals (`evals/`): `profiles.jsonl` (20 profiles, `split` dev 12 / test 8: tune on dev only, test for final
numbers). `pool.jsonl` = per profile the union of top 15 vector/text/hybrid, deduped by group, shuffled
`order`, job snapshot; existing profiles are kept (labels stay valid). `labels.jsonl` (0/1/2, null = skip,
last line wins) and `reason_labels.jsonl` are written by the Streamlit `label_app.py`; store helpers in
`common.py`, metrics in `metrics.py` (unlabelled = 0; `judged@k` reports coverage). `run.py` re-ranks a
frozen candidate snapshot (`cache/snapshot.json.gz`) via `engine.rank_pool` (use_cache=False) and sends
every LLM call through `llm_cache.py` (`cache/llm.jsonl`, keyed by model tag + prompt + sample;
`--offline` replays only, a miss marks the profile missing). Judge prompt `prompts/judge_reasons_v1.txt`
must use a different model from the re-rankers. Output `evals/results/<date>_<sha>.json` + `.md`.
Ranking rows are compared on the profiles every variant completed (n per row, plus a per-profile table);
offline misses raise `LLMAbort` (the engine stops the profile, no per-job fallback) and are summarised as one
line per run; kappa is shown with label prevalence and flagged when one class is > 90%. Quota stops are
resumable: re-running the same command replays everything cached and only asks for the rest.

```bash
python -m evals.build_pool                 # needs DB + embedder, no LLM
streamlit run evals/label_app.py           # label jobs (0/1/2, S skip, U undo), then reasons
python -m evals.run [--split dev|test|all] [--variants ...] [--stability 3] [--offline] [--no-judge]
```
