# WhyMatch

**Job matching that explains every match - with quotes from the job description, verified in code.**

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white)
![tests](https://img.shields.io/badge/tests-719_passing-brightgreen)

<p align="center">
  <img src="docs/images/telegram-match.png" alt="A WhyMatch match in Telegram" width="380">
  <br>
  <em>A match as delivered in Telegram: fit, reasons in plain words, and the exact job-description line behind each reason.</em>
</p>

## The problem

Job boards return keyword matches and never say why.
LLMs explain fluently, but they invent evidence.
WhyMatch ranks jobs for one person and backs every reason with a quote it checks exists in the posting.

## How it works

```mermaid
flowchart LR
    A[ATS APIs<br>Greenhouse, Lever, Ashby,<br>SmartRecruiters, Workable] --> B[Ingestion<br>dedupe, ghost scoring,<br>country, remote, seniority, function]
    B --> C[(Postgres + pgvector)]
    C --> D[Hard filters]
    D --> E[Hybrid search<br>full-text + vector, RRF,<br>company cap]
    E --> F[LLM re-rank<br>strict JSON schema]
    F --> G[Grounding check]
    G --> H[Top 3]
    H --> I[Telegram]
```

- **Ingestion** pulls public job boards nightly, collapses reposts and multi-city copies, scores "ghost" listings, and derives country, remote scope, seniority and job function.
- **Postgres + pgvector** stores jobs with 384-dim `bge-small-en-v1.5` embeddings next to a full-text index.
- **Hard filters** (country, remote, seniority, years, function, excluded companies) run inside the SQL query, before any ranking.
- **Hybrid search** fuses full-text and vector rankings with Reciprocal Rank Fusion and keeps at most 2 jobs per company.
- **LLM re-rank** scores the top 12 jobs in batches of 5 against the profile; replies must match a strict JSON schema.
- **Grounding check** keeps a reason only if its quote is found in the full job description (exact, or at least 90% similar after normalisation) and isn't boilerplate or a section heading.
- **Top 3**, at most one per company, go to the user's Telegram chat, which also handles onboarding from a resume.
- **Deployment:** it runs on one AWS EC2 instance with Docker Compose (Postgres, bot, worker), and a nightly cron job ingests and embeds new jobs and queues the morning matches.

<p align="center">
  <img src="docs/images/telegram-profile.png" alt="Profile confirmation in Telegram" width="380">
  <br>
  <em>Onboarding: a profile extracted from a resume, confirmed by the user before anything is matched.</em>
</p>

## Results

From [`evals/results/2026-12-15_1c5e575.md`](evals/results/2026-12-15_1c5e575.md) and [`evals/results/fabrication_check.md`](evals/results/fabrication_check.md) (dev split), [`evals/results/2026-12-09_31aa6a6.md`](evals/results/2026-12-09_31aa6a6.md) (LLM judge) and [`evals/capacity/2026-12-09.md`](evals/capacity/2026-12-09.md).
**Early** = measured on the 2026-12-09 run, which stopped at the daily free-tier quota after 9 of the 12 dev profiles.

| What | Result | Measured on |
|---|---|---|
| Retrieval recall@12 of great-fit jobs | vector 0.703 · text 0.697 · **hybrid 0.816** | 12 dev profiles |
| NDCG@3 | hybrid alone 0.582 → **+ re-rank v4 0.804** | 12 dev profiles, same for both |
| Great-fit share of the top 3 | hybrid alone 44% → **+ re-rank v4 67%** | 12 dev profiles, same for both |
| Proposed quotes that pass the grounding check | 89% | 12 dev profiles |
| Proposed quotes not found in the posting | first prompt 14.8% (39/263) → **current 1.2% (2/160)** | 12 dev profiles |
| LLM judge vs my labels: "quote supports claim" | 90% agreement, Cohen's κ 0.662 | 50 reasons (early) |
| LLM tokens per user per night | 13,381 first night → **2,102** after (incremental re-rank) | 3 demo profiles |
| Users per day on Groq's free tier (`gpt-oss-20b`) | 15 brand-new, or **95** returning | capacity estimate |

The test split (8 profiles, 166 labels) is held out and not yet reported.

## How I evaluate it

- **391 blind human labels** (0 / 1 / 2) on 20 profiles, written against a [rubric](evals/RUBRIC.md). The labelling tool shows no model scores, in a shuffled order.
- **Unbiased pool:** each profile's jobs to label are the union of the top 15 from vector, text and hybrid search, so no method gets an advantage.
- **Dev / test split:** 12 dev profiles to tune on, 8 test profiles kept for final numbers.
- **Metrics:** recall@12/20, NDCG@3/10, precision@3, grounding pass rate, top-3 stability across runs, tokens and latency. Ranking comparisons use only profiles every variant completed.
- **LLM judge** (a different model from the re-ranker) rates each shown reason; I checked it against 50 reasons I labelled myself.
- Every eval LLM call is cached, so `--offline` replays a run without using any quota.

Grounded is not the same as supported: a quote can exist verbatim in the posting and still not back the claim made about it. That is why the judge checks support separately (78% yes, 15% partial, 7% no on shown reasons).

## Design decisions

- **Hybrid search with RRF.** Full-text catches exact stack names, vectors catch paraphrases; rank fusion needs no score calibration. Trade-off: two retrievals per query and an `rrf_k` constant to tune.
- **Quote verification in code, not in the prompt.** Reasons whose quote isn't in the description are dropped, and the shown quote is replaced by the source line itself. Trade-off: one re-ask for jobs left with too few grounded reasons, and occasional good reasons lost to the fuzzy threshold.
- **Strict structured output with per-job fallback.** Groq's `json_schema` mode for `gpt-oss` models, validated again with pydantic; a batch that fails or skips a job is retried one job at a time. Trade-off: more calls on a bad batch.
- **Incremental nightly re-ranking with per-model quota fallback.** Assessments are cached per (profile, job, prompt version), so a night only pays for new or changed jobs; a daily-quota error moves to the next model in a chain instead of retrying. Trade-off: cached scores don't see a job's metadata changes unless its content hash changes.
- **Postgres as the job queue.** `FOR UPDATE SKIP LOCKED` lets workers claim match requests without Redis or a broker. Trade-off: polling, and throughput bound by the database.
- **Migrations with checksums.** Numbered SQL files, each applied once and checksummed; the runner refuses to start if an applied file changed. Trade-off: every fix is a new migration.

## What I learned

- **Company boilerplate breaks remote detection.** Lines like "we have a hybrid working policy ... work from home" made office jobs look remote; description evidence now has to be about *this role*.
- **The model quotes whatever it sees.** With title and company as lines in the job text (prompt v1), they came back as "evidence"; v2 moved them into tag attributes the prompt forbids quoting, and grounding now drops section headings too. 33 of v1's 39 not-found quotes were prompt metadata (location, detected level, title).
- **On a free tier, rate limits set the speed, not the model.** A cold run for one user took 3-4 minutes, mostly waiting for the 8,000 tokens/minute window; an incremental night for the same user took under 2 seconds.
- **Caching per job changes the economics.** Incremental re-ranking cut tokens per user per night from 13,381 to 2,102, moving capacity from 15 to 95 users a day on the same quota.
- **Labelling finds bugs the metrics can't.** While labelling I found "Associate Manager" titles classed as entry level, and a Master's-only internship matched to an undergraduate with no warning. Both are fixed: jobs asking 3+ years are never entry, and prompt v5 adds eligibility concerns.

## Limitations

- **Thin India entry-level supply.** Public ATS boards skew to the US; 3 of 12 dev profiles have two or fewer great-fit jobs in their labelled pool.
- **Free-tier LLM limits.** 200,000 tokens/day and 8,000 tokens/minute per model on Groq cap users per day and slow cold runs.
- **Small eval set.** 20 profiles, one labeller, and the re-rank comparison covers the 12 dev profiles.
- **Pay is not ingested yet.** Profiles can state a minimum pay, but job salaries are not parsed, so it can't filter.

## Run it locally

Needs Docker, Python 3.12, a [Groq](https://console.groq.com) API key and a Telegram bot token.

```bash
git clone <repo-url> whymatch && cd whymatch
cp .env.example .env        # set POSTGRES_*, LLM_PROVIDER=groq, GROQ_API_KEY, TELEGRAM_BOT_TOKEN
docker compose up -d db     # Postgres 16 + pgvector on localhost:5433

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

python scripts/migrate.py                    # apply migrations
python scripts/ingest.py --limit-boards 20   # fetch jobs, then embed them
python scripts/search.py "python backend intern"   # sanity check

python scripts/bot.py       # terminal 1: Telegram bot
python scripts/worker.py    # terminal 2: computes and sends matches

pytest -m "not db"          # offline tests: fake embedder and LLM, no network
pytest -m db                # tests that need the Compose database
```

**Windows (Git Bash):** create the venv with `py -3.12 -m venv .venv`, activate it with `source .venv/Scripts/activate`, and use `python` instead of `python3.12`. Everything else is the same.

## Project structure

```
app/          FastAPI app and core: ingest, embeddings, retrieval, matching, llm, bot
config/       job boards to ingest (companies.txt)
db/           first-init SQL (pgvector extension)
evals/        profiles, labels, labelling tool, metrics, LLM judge, results
migrations/   numbered, checksummed schema migrations
prompts/      versioned LLM prompts (re-rank, judge, agent, resume)
scripts/      CLI entry points: ingest, embed, bot, worker, nightly, benchmarks
tests/        pytest suite, offline by default, with fakes and fixtures
```

## Roadmap

- Report the held-out test split.
- Ingest and filter on pay.
- Paste a job link and get it scored against your profile.

---

Built by Debopam Ghosh · [LinkedIn](https://www.linkedin.com/in/debopam-ghosh12/) · [debopamghosh2004@gmail.com](mailto:debopamghosh2004@gmail.com)
