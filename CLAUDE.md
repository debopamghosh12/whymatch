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

```bash
docker compose up -d --build     # db (pgvector) + api on :8000
pytest -m "not db"               # offline tests
pytest -m db                     # tests that need the Compose DB
python scripts/migrate.py        # apply pending migrations (uses DATABASE_URL)
```
